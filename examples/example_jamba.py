import torch
from transformers import AutoTokenizer
from mambapy.jamba import from_pretrained

"""
* 'TechxGenus/Mini-Jamba'
* 'ai21labs/Jamba-v0.1'
"""

device = "cuda" if torch.cuda.is_available() else "cpu"
model_name = "TechxGenus/Mini-Jamba"
model = from_pretrained(
    model_name,
)

tokenizer = AutoTokenizer.from_pretrained(model_name, legacy=False)

output = model.generate(
    tokenizer,
    prompt="Mamba is a type of deep learning architecture that",
    max_tokens=50,
    temperature=0.2,
    top_k=10,
    batch_size=1,
)
print(output)
