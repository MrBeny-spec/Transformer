import torch

from lec_4_pytorch.model_base.core.mod1_tokenizer import tokenizer
from lec_4_pytorch.model_base.config import token_dimensions

embedding = torch.nn.Embedding(tokenizer.vocab_size, token_dimensions)

print(embedding)


