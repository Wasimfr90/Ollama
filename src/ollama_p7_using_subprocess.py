# ollama Python Library - Create a Custom Model in Code

import subprocess

# Write Modelfile
modelfile_content = """FROM llama3.2
SYSTEM You are a very smart assistant who knows everything about the ocean. You are very succinct and informative.
PARAMETER temperature 0.1
"""

with open("Modelfile", "w") as f:
    f.write(modelfile_content)

# Call CLI to create model
subprocess.run(["ollama", "create", "knowitall", "-f", "Modelfile"])

# Now generate with the new model
import ollama
res = ollama.generate(model="knowitall", prompt="Why is the ocean salty?")
print(res["response"])
