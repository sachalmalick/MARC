import marc.utils
from cad_sequence import CADSequence
from marc.models import ModelInfArgs
from marc.constants import GENERATIONS_DIR
from dataclasses import dataclass, field
from pathlib import Path
import uuid


@dataclass
class GenerationConfig:
    eval_args: ModelInfArgs
    design_args: ModelInfArgs
    max_num_tries: int = 10
    rl: bool = False
    max_eval_tries: int = 3
    target_eval_score: int = 8
    use_metrics: bool = False
    generations_dir: Path = GENERATIONS_DIR
    num_imgs: int = 3

    
@dataclass
class GenerationRequest:
    gen_id: str
    object_description: str
    cfg: GenerationConfig
    gt_cad: CADSequence = None

def generate(orchestrator,
            description: str,
            cfg: GenerationConfig,
            gt_cad: CADSequence = None,
            generation_id=None):
    if(generation_id == None):
        generation_id = str(uuid.uuid4())
    req = GenerationRequest(
        gen_id = generation_id,
        object_description = description,
        cfg = cfg,
        gt_cad = gt_cad
    )
    return orchestrator.loop(req)