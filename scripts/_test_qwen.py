import sys
from openai import OpenAI


def load_key(name):
    with open("/root/autodl-tmp/.env") as f:
        for line in f:
            if line.startswith(name + "="):
                return line.strip().split("=", 1)[1]
    return ""


key = load_key("DASHSCOPE_API_KEY")
print("key loaded:", (key[:10] + "...") if key else "MISSING")
client = OpenAI(api_key=key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1", timeout=60)
r = client.chat.completions.create(
    model="qwen-max",
    messages=[{"role": "user", "content": "Reply with exactly: OK"}],
    max_tokens=8, temperature=0,
)
print("model:", r.model)
print("reply:", r.choices[0].message.content)
print("usage:", r.usage.prompt_tokens, "in /", r.usage.completion_tokens, "out")
