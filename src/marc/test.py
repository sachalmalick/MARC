import transformers
import torch

model_id = "meta-llama/Meta-Llama-3.1-70B"
messages = [
    {"role": "user", "content": "Who are you?"},
]
pipe = transformers.pipeline("text-generation", model="meta-llama/Llama-3.1-70B-Instruct")
pipe(messages)