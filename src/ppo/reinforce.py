from marc.orchestrator import Orchestrator
from marc.generation import GenerationRequest
from marc.models import *
from trl import PPOTrainer, PPOConfig
import torch

class TrainingOrchestrator(Orchestrator):
    def __init__(
        self,
        design_model=Claude,
        eval_model=GPT4o
    ):
        super.__init__(design_model=design_model, eval_model=eval_model)
        self.ppo_config = PPOConfig(
            learning_rate=1.41e-5,
            batch_size=8,
            mini_batch_size=4,
            gradient_accumulation_steps=1,
            optimize_cuda_cache=True,
            early_stopping=True,
            target_kl=0.1
        )
        self.ppo_trainer = PPOTrainer(
            config=self.ppo_config,
            model=self.design_model.model,
            tokenizer=self.design_model.tokenizer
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

    def training_loop(self):
        query_tensor = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        response_tensor = self.tokenizer.encode(response, return_tensors="pt").to(self.device)
        
        self.ppo_trainer.step(
            queries=query_tensor,
            responses=response_tensor,
            rewards=torch.tensor([reward]).to(self.device)
        )