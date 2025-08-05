from marc.prompts import *
from marc.models import Qwen8B, Claude, GPT4o, ModelInfArgs
from marc.apiutils import encode_image
from marc.codeutils import get_tag_data
from marc.logger import get_logger

class Agent():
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
    def create_model_message(response: str):
        message = {
            "role": "assistant",
            "content": [
                {"type": "text", "text": response}
            ]
        }
        return message

    @staticmethod
    def create_user_message(text: str, images: [], img_type="jpeg"):
        message = {
            "role": "user",
            "content": [
                {"type": "text", "text": text}
            ]
        }
        for image in images:
            img_b64_str = encode_image(image)
            message["content"].append(
                {
                    "type": "image_url", 
                    "image_url": f"data:image/{img_type};base64,{img_b64_str}"
                }
            )
        return message

class DesignAgent(Agent):
    def __init__(self, model_cls, sys_prompt = SYS_PROMPT2, max_new_tokens = 300, rank=0):
        self.device = f"cuda:{rank}"
        model_state = model_cls.create(sys_prompt)
        self.model = model_state.model
        self.max_tokens = max_new_tokens
        self.chat_history = model_state.chat_history
        self.design_state = None
        self.logger = get_logger()
    
    def prompt(self, text: str, images: list = [], use_template = False, args: ModelInfArgs = ModelInfArgs()):
        if(use_template):
            text = DESIGN_AGENT_TSK.format(prompt=text)
        message = Agent.create_user_message(text, images)
        self.chat_history.append(message)
        self.logger.debug(self.chat_history)
        output_text = self.model.inference(self.chat_history, args = args)
        self.chat_history.append(Agent.create_model_message(output_text))
        return output_text


class EvalAgent(Agent):

    def __init__(self, model_cls, sys_prompt=EVAL_SYS_PROMPT, max_new_tokens = 300, rank=0):
        self.device = f"cuda:{rank}"
        model_state = model_cls.create(sys_prompt)
        self.model = model_state.model
        self.max_tokens = max_new_tokens
        self.chat_history = model_state.chat_history
        self.chat_history.append(Agent.create_system_message(EVAL_SYS_PROMPT, name="developer"))
        
    def prompt(self, desc, pred_images: list = [], args: ModelInfArgs = ModelInfArgs()):
        prompt = EVAL_TASK_PROMPT.format(description=desc)
        message = Agent.create_user_message(prompt, images=pred_images)
        self.chat_history.append(message)
        output_text = self.model.inference(self.chat_history, args = args)
        self.chat_history.append(Agent.create_model_message(output_text))
        return output_text

    @staticmethod
    def parse_response(response):
        appearance = get_tag_data(response, "appearance")
        adherance = get_tag_data(response, "adherance", func=int, format="an int")
        detail = get_tag_data(response, "detail", func=int, format="an int")
        consistency = get_tag_data(response, "consistency", func=int, format="an int")
        corectness = get_tag_data(response, "corectness", func=int, format="an int")
        feedback = get_tag_data(response, "feedback")
        return {
            "appearance": appearance,
            "adherance": adherance,
            "detail": detail,
            "consistency": consistency,
            "corectness": corectness,
            "feedback": feedback,
        }

    @staticmethod
    def compute_avg_score(scores):
        return (scores["adherance"] + scores["detail"] + scores["consistency"] + scores["corectness"])/4
