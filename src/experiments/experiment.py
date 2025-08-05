from dataclasses import dataclass
from marc.orchestrator import Orchestrator, SubmissionStatus
from marc.generation import GenerationConfig, generate
from marc.models import *
from constants import *
from abc import ABC, abstractmethod
from marc.logger import get_logger
from utils import get_descriptions, load_data
import pickle
from pathlib import Path
import time

@dataclass
class ExperimentConfig:
    name: str
    experiment_description: str
    generation_config: GenerationConfig
    design_agent_name: str
    eval_agent_name: str

class Experiment(ABC):
    CONFIG_FN = "config.pkl"
    CONFIG_DATA = "data.pkl"

    def __init__(self, orchestrator: Orchestrator, cfg: ExperimentConfig):
        self.orchestrator = orchestrator
        self.cfg = cfg
        self.logger = get_logger()
        self.output_dir, self.generated_dir = Experiment.setup_dirs(cfg.name)
    
    def save_data(self, data):
        output_file = self.output_dir / Path(Experiment.CONFIG_FN)
        data_file = self.output_dir / Path(Experiment.CONFIG_DATA)
        f = open(output_file, "wb")
        pickle.dump(self.cfg, f)
        f.close()
        f = open(data_file, "wb")
        pickle.dump(data, f)
        f.close()
        return self.output_dir

    @staticmethod
    def generated_dir(name):
        return Path(EXPERIMENTS_DIR) / Path(name)  / Path(GENERATED_DIR)
    
    @staticmethod
    def output_dir(name):
        return Path(EXPERIMENTS_DIR) / Path(name)

    @staticmethod
    def setup_dirs(exp_name):
        output_dir = Experiment.output_dir(exp_name)
        generated_dir = Experiment.generated_dir(exp_name)
        output_dir.mkdir(parents=True, exist_ok=True)
        generated_dir.mkdir(parents=True, exist_ok=True)
        return output_dir, generated_dir
        
    @classmethod
    def load_and_analyze(cls, experiment_name):
        print(f"Loading data for {experiment_name}")
        output_dir = Path(EXPERIMENTS_DIR) / experiment_name
        config = output_dir / Path(Experiment.CONFIG_FN)
        data = output_dir / Path(Experiment.CONFIG_DATA)
        cfg = load_data(config)
        data = load_data(data)
        print(f"Showing important stats for {cfg.name}")
        cls.analyze_data(output_dir=data, cfg=config, data=data)


    @staticmethod
    @abstractmethod
    def analyze_data(output_dir: Path, cfg: ExperimentConfig, data = None):
        pass

    def run(self):
        self.logger.info(f"Running experiment: {self.cfg.name}")
        start = time.time()
        data = self.exp()
        end = time.time()
        output_file = self.save_data(data)
        dur = end - start
        self.logger.info(f"Done with experiment: {self.cfg.name} took {dur} seconds...data saved to {str(output_file)}")



class DataCollection(Experiment):
    def __init__(self,
                 design_model: Model,
                 eval_model: Model,
                 exp_cfg: ExperimentConfig,
                 input_data: list):
        orchestrator = Orchestrator(
            design_model=design_model,
            eval_model=eval_model
        )
        self.input_data = input_data
        super().__init__(orchestrator=orchestrator, cfg=exp_cfg)
    
    def exp(self):
        responses = []
        for input_sample in self.input_data:
            try:
                description = input_sample["description"]
                sample_id = input_sample["id"]
                gt_cad = input_sample.get("gt_cad")
                self.logger.info(f"Running {sample_id} with description: {description}")
                response = generate(self.orchestrator,
                        cfg=self.cfg.generation_config,
                        description=description,
                        gt_cad=gt_cad)
                responses.append({"sample_id": sample_id, "response": response})
            except Exception as e:
                self.logger.exception(f"Exception for: {sample_id}")
        return responses


class NoRLDataCollection(DataCollection):
    def __init__(self, design_model: Model, cfg: ExperimentConfig, input_data: list):
        super().__init__(design_model=design_model,
                         eval_model=None,
                         exp_cfg=cfg,
                         input_data=input_data)
    @staticmethod
    def analyze_data(output_dir: Path, cfg: ExperimentConfig, data = None):
        orchestration_responses = [i["response"] for i in data]
        metrics = {
            "total_failed" : 0,
            "no_attempts" : 0,
            "total_succeeded" : 0
        }
        succeeded_on = []
        if(len(orchestration_responses) == 0):
            print("No data")
            return {}
        for response in orchestration_responses:
            num_submits = len(response.submissions) 
            if(num_submits == 0):
                metrics["no_attempts"]+=1
            elif(response.submissions[-1].status == SubmissionStatus.SUCCESS):
                metrics["total_succeeded"]+=1
                succeeded_on.append(num_submits)
            else:
                metrics["total_failed"]+=1
        if(len(succeeded_on) > 0):
            metrics["avg_tries_to_success"] = sum(succeeded_on) / len(succeeded_on)
        print(metrics)
        return metrics

def get_input_data(num_samples=1):
    descriptions = get_descriptions()
    descriptions = [{"id": i, "description": descriptions[i]} for i in descriptions]
    descriptions = descriptions[:num_samples]
    return descriptions

def design_without_help(exp_name, model_name=None, model=None, num_samples=5):
    input_data = get_input_data(num_samples=num_samples)
    cfg = ExperimentConfig(
        name=exp_name,
        experiment_description=f"Simple no RL pipeline for {model_name} with 5 prompts",
        generation_config=GenerationConfig(
                rl=False,
                design_args=ModelInfArgs(
                    max_new_tokens=1000
                ),
                eval_args=ModelInfArgs(),
                generations_dir=Experiment.generated_dir(exp_name)
            ),
        design_agent_name=model_name,
        eval_agent_name=None
    )
    exp = NoRLDataCollection(design_model=model, cfg=cfg, input_data=input_data)
    exp.run()
    return NoRLDataCollection, exp_name

def analyze_experiments(exp_cls, exp_names):
    for exp in exp_names:
        exp_cls.load_and_analyze(exp)

def can_create_valid_code_test(sample_sizes, design_models, run=False, analyze=True):
    experiments = []
    for model in design_models:
        for samples in sample_sizes:
            exp_name = f"{model.name}_{samples}_prompts_no_rol"
            if(run):
                design_without_help(exp_name, model_name=model.name, model=model, num_samples=samples)
            experiments.append(exp_name)
    print(experiments)
    if(analyze):
        analyze_experiments(NoRLDataCollection, experiments)


def run_experiments():
    can_create_valid_code_test([5], [Llama70B], run=True, analyze=True)

if __name__ == "__main__":
    run_experiments()