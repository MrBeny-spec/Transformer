import torch


from lec_4_pytorch.model_GPT2.core.module1_tokenizer import tokenizer
from lec_4_pytorch.model_GPT2.core.module2_embedding import embedding
from lec_4_pytorch.model_GPT2.core.module3_attention import attention


ids = torch.tensor([tokenizer.encode("hello world, from other side")]) 
emb = embedding.forward(ids)

attention.forward(emb)
