import config
from openai import OpenAI

GROQ_URL = "https://api.groq.com/openai/v1"
MODELS = getattr(config, "GROQ_MODELS", ["gpt-4o", "llama-3.1-8b-instant", " mixtral-8x7b-32768"])

def generate_response(prompt: str, temperature: float = 0.5, max_toxens: int =512) -> str:
    key = getattr(config, "GROQ_API_KEY", None)
    if not key:
        raise ValueError("GROQ_API_KEY is not set in config.py")

    c = OpenAI(api_key=key, base_url=GROQ_URL)
    last_err= None
    for model in MODELS:
        try:
            response = c.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=temperature,
                max_tokens=max_toxens
            )
            return response.choices[0].message.content
        except Exception as e:
            last_err = e
    return (
        "Groq model Failed. \n"
        f"Attempted models: {MODELS}. \n"
        f"Error: {last_err}"
        "FIX: \n"
        "Switch to hf by importting hf.py in main.py or replace groq model in groq.py"
    )