import os
import time
from openai import OpenAI

client = OpenAI(
    base_url=os.getenv(
        "LOCAL_LLM_URL",
        "http://127.0.0.1:8080/v1"
    ),
    api_key="local",
    timeout=600,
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
                "Explain ternary quantization "
                "using a simple numerical example."
            )
        }
    ],
    temperature=1.0,
    top_p=0.95,
    max_tokens=2048
)

elapsed = time.perf_counter() - start

print(response.choices[0].message.content)
print("Finish reason:", (
    response.choices[0].finish_reason
))
print(f"Elapsed: {elapsed:.2f} seconds")

if response.usage:
    print(
        "Completion tokens:",
        response.usage.completion_tokens
    )
