# ollama Python Library - show Function

import ollama


response = ollama.list()
# print(response)

# == show example ==
res = ollama.generate(
    model = "llama3.2",
    prompt= "Tell me a short story and make it funny",

)
# print(res)
# print(res["message"]["content"])

print(ollama.show("llama3.2"))

