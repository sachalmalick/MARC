CLAUDE_KEY = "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"
OPENAI_KEY = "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"
import os
import anthropic
import openai
import base64
import imghdr

os.environ['ANTHROPIC_API_KEY'] = CLAUDE_KEY
os.environ['OPENAI_API_KEY'] = OPENAI_KEY
client = anthropic.Anthropic()

def anthropic_request(client, system, messages):
    message = client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=1000,
        temperature=0,
        system=system,
        messages = messages
    )
    return message.content

def openai_client():
    client = openai.OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY"),
    )
    return client

def vllm_client():
    openai_api_key = "EMPTY"
    openai_api_base = "http://localhost:8000/v1"
    client = openai.OpenAI(
        api_key=openai_api_key,
        base_url=openai_api_base,
    )
    return client

# Your OpenAI API key
# Function to encode an image into base64
def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        image_data = image_file.read()
        mime_type = imghdr.what(None, image_data)  # Detect the file type
        return base64.b64encode(image_data).decode("utf-8")

def openai_inf():
    # Path to your image
    image_path = "/home/ec2-user/workspace/text2cad/bicycle.png"  # Replace with your image path
    encoded_image = encode_image(image_path)

    # Call GPT-4 Turbo with vision (GPT-4-turbo-vision)
    response = client.chat.completions.create(
        model="chatgpt-4o-latest",  # Supports image inputs
        messages=[
            {"role": "system", "content": "You are an AI assistant that can analyze images and text."},
            {"role": "user", "content": [
                {"type": "text", "text": "What do you see in this image?"},
                {"type": "image_url", "image_url": f"data:image/jpeg;base64,{encoded_image}"}
            ]}
        ],
        max_tokens=1000
    )
    # Print the response
    print(response.choices[0].message.content)


def vllm_inf():
    # Path to your image
    # Call GPT-4 Turbo with vision (GPT-4-turbo-vision)
    client = vllm_client()
    models = client.models.list()
    model_id = models.data[0].id
    response = client.chat.completions.create(
        model=model_id,  # Supports image inputs
        messages=[
            {"role": "system", "content": "You are an AI assistant that can analyze images and text."},
            {"role": "user", "content": [
                {"type": "text", "text": "What do you see in this image?"},
            ]}
        ],
        max_tokens=1000
    )
    # Print the response
    print(response.choices[0].message.content)

# vllm_inf()