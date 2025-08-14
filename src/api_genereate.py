import requests

url = "http://localhost:11434/api/generate"
data = {
    "model": "llama3.2",
    "prompt": "tell me a fun fact about Portugal",
    "stream": False
}

response = requests.post(url, json=data)
print(response.json())