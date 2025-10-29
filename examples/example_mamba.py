import torch
from transformers import AutoTokenizer
from mambapy.lm import from_pretrained


device = "cuda" if torch.cuda.is_available() else "cpu"
# 'state-spaces/mamba-2.8b-slimpj'
# 'state-spaces/mamba-2.8b'
# 'state-spaces/mamba-1.4b'
# 'state-spaces/mamba-790m'
# 'state-spaces/mamba-370m'
# 'state-spaces/mamba-130m'
model = from_pretrained("state-spaces/mamba-130m").to(device)
print(model)
tokenizer = AutoTokenizer.from_pretrained("EleutherAI/gpt-neox-20b")
output = model.generate(tokenizer, "Mamba is a type of")
print(output)
