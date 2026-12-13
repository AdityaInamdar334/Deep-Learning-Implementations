import os
import time
from openai import OpenAI

client = OpenAI(
    base_url=os.getenv(
        "LOCAL_LLM_URL",
        "http://127.0.0.1:8080/v1"
    ),
    api_key="local",
    timeout=300.0,
    max_retries=0
)
model = client.models.list().data[0].id
start = time.perf_counter()
response = client.chat.completions.create(
    model=model,
    messages=[
        {
            "role": "user",
            "content": (
                "Explain the difference between "
                "a language model and an AI agent."
            )
        }
    ],
    max_tokens=1024,
    temperature=0.6,
    top_p=0.95
)
elapsed = time.perf_counter() - start
print(response.choices[0].message.content)
print(f"\nLatency: {elapsed:.2f} seconds")
if response.usage:
    print(
        "Completion tokens:",
        response.usage.completion_tokens
    )
