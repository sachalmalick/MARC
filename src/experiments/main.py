from marc.generate import generate_data
from marc.models import Claude, GPT4o
from marc.orchestrator import Orchestrator


orchestrator = Orchestrator(design_model=Claude, eval_model=GPT4o)
descriptions = []
for description in descriptions:
    print()
description = "rectangular prism with a flat top and bottom, and a curved side. The length of the curved side is twice the length of the flat sides. The height of the prism is half the length of the curved side."
data = generate_data(orchestrator=orchestrator, description=orchestrator)
print(data)