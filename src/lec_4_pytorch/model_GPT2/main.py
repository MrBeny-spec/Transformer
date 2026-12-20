import torch


from lec_4_pytorch.model_GPT2.core.module1_tokenizer import tokenizer
from lec_4_pytorch.model_GPT2.core.module2_embedding import embedding
from lec_4_pytorch.model_GPT2.core.module3_attention import attention


print("Input string which will be put into transformer: ")
#input_string = "I still love her, but whatever right"
input_string = "Hello world"
print(input_string, "\n")

# Module 1
ids = torch.tensor([tokenizer.encode(input_string)]) 
print("Output after tokenization of said input is list of unique ids for input string: ")
print(ids, "\n")

# Module 2
emb = embedding.forward(ids)
print("Output after embedding of said list of tokens: ")
print(emb, "\n")

# Module 3
att = attention.forward(emb)
print("Output after attention of said embedding matrix: ")
print(att, "\n")

# Module 4
