# Program to generate response without streaming.

import requests
import json

# Ollama API endpoint
url = "http://localhost:11434/api/generate"

# Request data
data = {
    "model": "llama3.2",  # ✅ Use the exact model name from `ollama list`
    "prompt": "Tell me a short story and make it funny",
    "stream": False  # ❌ No streaming, get full response
}

# Send request
response = requests.post(url, json=data)

# Check response status
if response.status_code == 200:
    # Convert JSON response to Python dict
    result = response.json()

    # Extract the generated text
    generated_text = result.get("response", "")
    print("\nGenerated Text:\n", generated_text)
else:
    print("Error:", response.status_code, response.text)