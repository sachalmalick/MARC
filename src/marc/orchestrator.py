import marc.utils as utils
from marc.agents import *
from marc.codeutils import *
from marc.errors import *
from marc.metrics import *
from marc.models import Llama70B, Claude, GPT4o
from marc.generation import GenerationRequest, GenerationConfig
from marc.logger import get_logger
import pickle
import uuid
from marc.constants import *
from enum import Enum
import pathlib
from pathlib import Path
from dataclasses import dataclass

class SubmissionStatus(Enum):
    FORMAT_FAILURE = 0
    CODE_FAILURE = 1
    INVALID_MODEL = 2
    EVAL_FAILURE = 3
    REFINEMENT = 4
    SUCCESS = 5

class Submission:
    def __init__(
        self,
        sid = None,
        reply = None,
        renders = False,
        complete = False,
        evaluation = None,
        status = None
    ):
        self.sid = sid
        self.reply = reply
        self.renders = renders
        self.complete = complete
        self.evaluation = evaluation
        self.status = status

    def __str__(self):
        return str({
            "reply": self.reply,
            "renders": self.renders,
            "complete": self.complete,
            "evaluation": self.evaluation,
            "status": self.status,
            "sid": self.sid
        })

    def __to_dict__(self):
        return {
            "reply": self.reply,
            "renders": self.renders,
            "complete": self.complete,
            "evaluation": self.evaluation,
            "sid": self.sid
        }

    def __repr__(self):
        return str(self)

@dataclass
class OrchestratorResponse:
    submissions: list[SubmissionStatus]
    req: GenerationRequest = None

class Orchestrator:
    def __init__(
        self,
        design_model=Claude,
        eval_model=GPT4o
    ):
        self.logger = get_logger()
        self.design_agent = DesignAgent(design_model)
        if(eval_model != None):
            self.eval_agent = EvalAgent(eval_model)
    
    def evaluation_loop(self, cfg, images):
        response = self.eval_agent.prompt(cfg.object_description, pred_images = images, args=cfg.eval_args)
        for i in range(0, cfg.max_eval_tries):
            self.logger.info(f"Eval Attempt {i}")
            try:
                response_data = EvalAgent.parse_response(response)
                return response_data
            except Exception as e:
                msg = str(e)
                self.logger.error(msg)
                response = f'There was a problem with your response.  {msg}.  Please try again'
                images = []
        return None

    def next_prompt(self, req, index, response, gt_cad=None):
        try:
            sid = f'subm_{index}'
            code_req = Orchestrator.create_code_request(response, req.cfg.generations_dir, req.gen_id, sid)
            code = try_code_submission(code_req)
        except NoCodeError as nce:
            response = "The code provided is not contained within <code></code> tags so it cannot be evaluated."
            return Submission(sid=sid, reply=response, status=SubmissionStatus.FORMAT_FAILURE)
        except CodeExecutionError as cee:
            response = "The provided code could not run please correct it.  output: " + cee.message
            status = SubmissionStatus.CODE_FAILURE
            if("Exception: Invalid Model" in cee.message):
                status = SubmissionStatus.INVALID_MODEL
            return Submission(sid=sid, reply=response, status=status)

        if(req.cfg.use_metrics):
            metrics = Orchestrator.collect_metrics(sid, gt_cad, code_req.imgs_dir)
        else:
            metrics = {}

        reply="Rendered"
        complete=True
        status=SubmissionStatus.SUCCESS
        if(req.cfg.rl):
            images=[str(code_req.imgs_dir/Path(f"output_{i}.jpg")) for i in range(0, req.cfg.num_imgs)]
            eval_response = self.evaluation_loop(req.cfg, images)
            if(eval_response != None):
                response_str, response_dic  = eval_response
                metrics["llm_judge"] = response_dic
                reply = "Using feedback"
                avg_score = EvalAgent.compute_avg_score(response_dic)
                self.logger.info(f"avg score: {avg_score}")
                status=SubmissionStatus.REFINEMENT
                complete = avg_score >= req.cfg.target_eval_score
                if(complete):
                    reply = "Satisfied judge"
                    status=SubmissionStatus.SUCCESS
            else:
                status=SubmissionStatus.EVAL_FAILURE
        
        return Submission(
            sid=sid,
            reply=reply,
            renders=True,
            complete=complete,
            evaluation = metrics,
            status=status
        )
    
    @staticmethod
    def collect_metrics(sid, gt_cad, generations_dir):
        fn = str(generations_dir / Path("code_" + str(sid) + ".py.pkl"))
        with open(fn, 'rb') as file:
            cad_seq = pickle.load(file)
            Orchestrator.collect_metrics_baseline(sid, cad_seq, gt_cad)

    @staticmethod
    def collect_metrics_baseline(sid, gt_cad, cad_seq):
        report_df, cm = gt_cad.generate_report(cad_seq,sid)
        metrics = get_metrics(gt_cad, cad_seq, report_df)
        metrics["cm"] = cm
        return metrics
    
    @staticmethod
    def create_code_request(code, base_dir, loop_id, submission_id):
        root_dir = base_dir / Path(loop_id) / Path(submission_id)
        code_dir = utils.make_subdir(root_dir, "code")
        imgs_dir = utils.make_subdir(root_dir, "imgs")
        cadpkls_dir = utils.make_subdir(root_dir, "cadpkls")
        return CodeRequest(
            subm_id = submission_id,
            code = code,
            code_dir=code_dir,
            imgs_dir=imgs_dir,
            pkl_dir=cadpkls_dir
        )


    def loop(self, req: GenerationRequest):
        args = req.cfg.design_args
        response = self.design_agent.prompt(req.object_description, use_template=True, args=args)
        submissions = []
        for i in range(0, req.cfg.max_num_tries):
            self.logger.info(f"Attempt: {i}")
            state = self.next_prompt(req, i, response, gt_cad=req.gt_cad)
            submissions.append(state)
            if(state.complete):
                return OrchestratorResponse(submissions=submissions, req=req)
            response = self.design_agent.prompt(state.reply, args=req.cfg.design_args)
        return OrchestratorResponse(submissions=submissions, req=req)