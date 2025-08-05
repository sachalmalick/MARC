from abc import ABC, abstractmethod
from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor, AutoModelForCausalLM
from qwen_vl_utils import process_vision_info
from marc.apiutils import CLAUDE_KEY, encode_image, openai_client, vllm_client
from dataclasses import dataclass, field

import anthropic
import os

MIN_PIXELS = 256*28*28
MAX_PIXELS = 1280*28*28

@dataclass
class ModelInfArgs:
    max_new_tokens: int = 300

class ModelState:
    def __init__(self, model, chat_history):
        self.model = model
        self.chat_history = chat_history

class Model:
    def __init__(self, name):
        self.name = name

    @abstractmethod
    def inference(self, chat_history):
        pass

    @abstractmethod
    def get_name(self):
        pass

    @staticmethod
    @abstractmethod
    def create(system_prompt, args: ModelInfArgs = ModelInfArgs()):
        pass

class GPT4o(Model):
    name = "gpt-4o"
    def __init__(self):
        super().__init__("gpt-4o")
        self.client = openai_client()

    def inference(self, chat_history, args: ModelInfArgs = ModelInfArgs()):
        response = self.client.chat.completions.create(
            model="chatgpt-4o-latest",
            max_tokens=args.max_new_tokens,
            messages = chat_history
        )
        return response.choices[0].message.content
    
    @staticmethod
    def create(sys_prompt):
        chat_history = [GPT4o.create_system_message(sys_prompt)]
        model = GPT4o()
        return ModelState(model, chat_history)

    @staticmethod
    def create_system_message(response: str, name="developer"):
        message = {
            "role": name,
            "content": [
                {"type": "text", "text": response}
            ]
        }
        return message

class Llama70B(Model):
    name = "llama-70b"
    def __init__(self, use_vllm = True):
        super().__init__("llama-70b")
        self.use_vllm = use_vllm
        if(use_vllm):
            self.client = vllm_client()
            models = self.client.models.list()
            self.model_id = models.data[0].id
        else:
            self.tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-70B-Instruct")
            self.model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-70B-Instruct", device_map="auto")
    
    def inference(self, chat_history, args: ModelInfArgs = ModelInfArgs()):
        if(self.use_vllm):
            return self.inference_vllm(chat_history, args=args)
        return self.inference_hf(chat_history, args=args)
    
    def inference_vllm(self, chat_history, args: ModelInfArgs = ModelInfArgs()):
        chat_completion = self.client.chat.completions.create(
            messages=chat_history,
            model=self.model_id,
            max_tokens=args.max_new_tokens
        )
        return chat_completion.choices[0].message.content

    def inference_hf(self, chat_history, args: ModelInfArgs = ModelInfArgs()):
        prompt = self.tokenizer.apply_chat_template(chat_history, tokenize=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda")
        outputs = self.model.generate(**inputs, max_new_tokens=args.max_new_tokens)
        input_ids = inputs["input_ids"]
        input_token_count = input_ids.shape[1]
        new_tokens = outputs[0][input_token_count:]
        response = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        response = Llama70B.clean_assistant_prefix(response)
        return response
    
    @staticmethod
    def create(sys_prompt, use_vllm=True):
        chat_history = [Llama70B.create_system_message(sys_prompt)]
        model = Llama70B(use_vllm=use_vllm)
        return ModelState(model, chat_history)
    
    @staticmethod
    def create_system_message(response: str, name="system"):
        message = {
            "role": name,
            "content": [
                {"type": "text", "text": response}
            ]
        }
        return message

    @staticmethod
    def clean_assistant_prefix(text):
        prefixes = ["assistant\n\n", "assistant\n", "assistant ", "assistant"]
        for prefix in prefixes:
            if text.startswith(prefix):
                return text[len(prefix):].strip()
        return text.strip()

class Claude(Model):
    name = "claude"
    def __init__(self, system_prompt):
        super().__init__("claude-3.5-sonnet")
        os.environ['ANTHROPIC_API_KEY'] = CLAUDE_KEY
        self.client = anthropic.Anthropic()
        self.system_prompt = system_prompt

    def inference(self, chat_history, args: ModelInfArgs = ModelInfArgs()):
        message = self.client.messages.create(
            model="claude-3-5-sonnet-20241022",
            max_tokens=args.max_new_tokens,
            temperature=0,
            system = self.system_prompt,
            messages = chat_history
        )
        return message.content[0].text
    
    @staticmethod
    def create(sys_prompt):
        chat_history = []
        model = Claude(sys_prompt)
        return ModelState(model, chat_history)

class Qwen8B(Model):
    def __init__(self, device):
        self.processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
        self.device = device
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2.5-VL-7B-Instruct", torch_dtype="auto"
        )
        self.model = self.model.to(device=device)

    def prepare_inputs(self, chat_history):
        text = self.processor.apply_chat_template(
            chat_history, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(chat_history)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(device=self.device)
        return inputs

    def inference(self, chat_history):
        inputs = self.prepare_inputs(chat_history)
        generated_ids = self.model.generate(**inputs, max_new_tokens=512)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text =self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return output_text[0]
