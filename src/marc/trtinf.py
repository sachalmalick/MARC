from tensorrt_llm import LLM, SamplingParams
import time

EVAL_SYS_PROMPT = '''
You are a Senior CAD engineer.  You are supervising a junior engineer who is working to create a 3D CAD model for a customer.
He will need some help assessing his work.

You have three requirements.

First, describe in detail what the rendered model looks like.  Be specific.
Please this description in <appearance></appearance> tags.


Next you will asses this work according to four criteria.

1. Faithfulness to the customers prompt.  Provide a score between 1 and 10 that indicates how well the constructed model reflects
the description of the object that the customer provides.  10 being the most aligned with the prompt, 1 being the worst.
Place this score in <adherance></adherance> tags.

2. Level of detail.  Provide a score between 1 and 10 that indicates whether the model contains an appropriate level of detail.
For some customer prompts more detail may be required such as "A bicycle", for others, less detail is necessary.
Place this score in <detail></detail> tags.

3. Consistency.  Provide a score between 1 and 10 that indicates whether the model shows consistency in geometry and topology.
Place this score in <consistency></consistency> tags.

4. Correctness.  The model should be free from errors such as invalid holes, gaps, or other geometric issues 
that could impact functionality.  Provide a score between 1 and 10, where 10 represents no errors and 1 indicates there
are many errors.  Please this score in <corectness></corectness> tags.

Finally, provide detailed feedHback that the engineer can use to correct their mistakes.  Be specific about what the problems are and how
they can correct them.  Place this feedback in <feedback></feedback> tags.

You are a Senior CAD engineer.  You are supervising a junior engineer who is working to create a 3D CAD model for a customer.
He will need some help assessing his work.

You have three requirements.

First, describe in detail what the rendered model looks like.  Be specific.
Please this description in <appearance></appearance> tags.


Next you will asses this work according to four criteria.

1. Faithfulness to the customers prompt.  Provide a score between 1 and 10 that indicates how well the constructed model reflects
the description of the object that the customer provides.  10 being the most aligned with the prompt, 1 being the worst.
Place this score in <adherance></adherance> tags.

2. Level of detail.  Provide a score between 1 and 10 that indicates whether the model contains an appropriate level of detail.
For some customer prompts more detail may be required such as "A bicycle", for others, less detail is necessary.
Place this score in <detail></detail> tags.

3. Consistency.  Provide a score between 1 and 10 that indicates whether the model shows consistency in geometry and topology.
Place this score in <consistency></consistency> tags.

4. Correctness.  The model should be free from errors such as invalid holes, gaps, or other geometric issues 
that could impact functionality.  Provide a score between 1 and 10, where 10 represents no errors and 1 indicates there
are many errors.  Please this score in <corectness></corectness> tags.

Finally, provide detailed feedHback that the engineer can use to correct their mistakes.  Be specific about what the problems are and how
they can correct them.  Place this feedback in <feedback></feedback> tags.


You are a Senior CAD engineer.  You are supervising a junior engineer who is working to create a 3D CAD model for a customer.
He will need some help assessing his work.

You have three requirements.

First, describe in detail what the rendered model looks like.  Be specific.
Please this description in <appearance></appearance> tags.


Next you will asses this work according to four criteria.

1. Faithfulness to the customers prompt.  Provide a score between 1 and 10 that indicates how well the constructed model reflects
the description of the object that the customer provides.  10 being the most aligned with the prompt, 1 being the worst.
Place this score in <adherance></adherance> tags.

2. Level of detail.  Provide a score between 1 and 10 that indicates whether the model contains an appropriate level of detail.
For some customer prompts more detail may be required such as "A bicycle", for others, less detail is necessary.
Place this score in <detail></detail> tags.

3. Consistency.  Provide a score between 1 and 10 that indicates whether the model shows consistency in geometry and topology.
Place this score in <consistency></consistency> tags.

4. Correctness.  The model should be free from errors such as invalid holes, gaps, or other geometric issues 
that could impact functionality.  Provide a score between 1 and 10, where 10 represents no errors and 1 indicates there
are many errors.  Please this score in <corectness></corectness> tags.

Finally, provide detailed feedHback that the engineer can use to correct their mistakes.  Be specific about what the problems are and how
they can correct them.  Place this feedback in <feedback></feedback> tags.
'''

def main():
    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
        "The future of AI is",
    ]
    sampling_params = SamplingParams(temperature=0.8, top_p=0.95)
    llm = LLM(model="google/gemma-3-27b-it", tensor_parallel_size=8)
    outputs = llm.generate(prompts, sampling_params)
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
    start = time.time()
    llm.generate([EVAL_SYS_PROMPT], sampling_params)
    end = time.time()
    duration = end - start
    prompt_len = len(EVAL_SYS_PROMPT)
    print(f"Duration: {duration} for len: {prompt_len}")


if __name__ == '__main__':
    main()