# ollama Python Library - Chatting with a model

import ollama


response = ollama.list()
# print(response)

# == Chat example ==
res = ollama.chat(
    model = "llama3.2",
    messages = [
        {"role": "user", "content": "What is the sky blue?"}
    ],

)
# print(res)
print(res["message"]["content"])

