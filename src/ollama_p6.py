# ollama Python Library - Create a Custom Model in Code

import ollama


# response = ollama.list()
# # print(response)
#
# # == show example ==
# res = ollama.generate(
#     model = "llama3.2",
#     prompt= "Tell me a short story and make it funny",
#
# )
# # print(res)
# # print(res["message"]["content"])
#
# print(ollama.show("llama3.2"))


# == Custom Model example ==
# == This will not work == check next example wih subprocess lib ==
modelfile = """
FROM llama3.2
SYSTEM You are very smart assistant who knows everything about ocean. You are very succinct and informative.
PARAMETER temperature 0.1
"""

ollama.create(model="knowitall", modelfile=modelfile)

res = ollama.generate(
    model="knowitall",
    prompt="why is the ocean salty?"
)

print(res["response"])
