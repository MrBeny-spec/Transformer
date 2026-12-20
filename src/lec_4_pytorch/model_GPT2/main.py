import torch

from lec_4_pytorch.model_GPT2.config import positional_context_length, token_dimensions
from lec_4_pytorch.model_GPT2.core.module1_tokenizer import GPT2Tokenizer
from lec_4_pytorch.model_GPT2.core.module2_embedding import InputEmbedding
from lec_4_pytorch.model_GPT2.core.module4_multihead import MultiHead

print("Input string which will be put into transformer: ")
#input_string = "I still love her, but whatever right"
input_string = "Hello world"
print(input_string, "\n")

# Module 1
tokenizer = GPT2Tokenizer()
tok = torch.tensor([tokenizer.encode(input_string)]) 
print("Output after tokenization of said input is list of unique ids for input string: ")
print(tok, "\n")

# Module 2
embedding = InputEmbedding(tokenizer.vocab_size, token_dimensions, positional_context_length)
emb = embedding.forward(tok)
print("Output after embedding of said list of tokens: ")
print(emb, "\n")

# Module 3
# This module is part of multihead, so for single head we have only this part, but for multiple heads we call module 4
# attention = AttentionHead() 
# att = attention.forward(emb)
# print("Output after attention of said embedding matrix: ")
# print(att, "\n")

# Module 4
multi_head = MultiHead()
m_head = multi_head.forward(emb)
print("Output after multiple attentions of said embedding matrix: ")
print(m_head, "\n")

# Module 5
