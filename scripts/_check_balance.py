import requests
key = open("/root/autodl-tmp/.env").read().split("DEEPSEEK_API_KEY=")[1].split("\n")[0].strip()
r = requests.get("https://api.deepseek.com/user/balance",
                 headers={"Authorization": f"Bearer {key}"})
print(r.json())
