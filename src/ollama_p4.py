# ollama Python Library - Chatting with a model with steaming

import ollama


response = ollama.list()
# print(response)

# == Chat example ==
res = ollama.chat(
    model = "llama3.2",
    messages = [
        {"role": "user", "content": "Why the ocean is salty?"}
    ],
    stream = True,

)
# print(res)
# print(res["message"]["content"])
for chunk in res:
    print(chunk["message"]["content"], end = "", flush= True)

