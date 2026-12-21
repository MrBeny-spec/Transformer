import torch

from lec_4_pytorch.model_GPT2.config import positional_context_length, token_dimensions
from lec_4_pytorch.model_GPT2.core.module1_tokenizer import GPT2Tokenizer
from lec_4_pytorch.model_GPT2.core.module2_embedding import InputEmbedding
from lec_4_pytorch.model_GPT2.core.module4_multihead import MultiHead
from lec_4_pytorch.model_GPT2.core.module5_feedforward import FeedForward


from torchinfo import summary
from torchview import draw_graph
import matplotlib.pyplot



print("Input string which will be put into transformer: ")
input_string = "I still love her, but whatever right"
#input_string = "Hello world"
print(input_string, "\n")

# Module 1
tokenizer = GPT2Tokenizer()
tok = torch.tensor([tokenizer.encode(input_string)]) 
print("Output after tokenization of said input is list of unique ids for input string: ")
print(tok, "\n")

# Module 2
embedding = InputEmbedding(tokenizer.vocab_size, token_dimensions, positional_context_length)
emb = embedding(tok)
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
m_head = multi_head(emb)
print("Output after multiple attentions of said embedding matrix: ")
print(m_head, "\n")

# Module 5

feed_forward = FeedForward()
f_forward = feed_forward(m_head)





summary(embedding, input_data=tok)
summary(MultiHead(), input_data=emb)
summary(FeedForward(), input_data=m_head)

# label each axis with the actual tokens
labels = [tokenizer.decode([i]) for i in tok[0].tolist()]

n = len(multi_head.multi_heads)
fig, axes = matplotlib.pyplot.subplots(1, n, figsize=(4 * n, 4))
for h, ax in enumerate(axes):
    w = multi_head.multi_heads[h].last_weight[0]  # [T, T], first batch item
    ax.imshow(w, cmap="viridis", vmin=0, vmax=1)
    ax.set_title(f"head {h}")
    ax.set_xticks(range(len(labels)), labels, rotation=90)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("attends to (key)")
    ax.set_ylabel("token (query)")
matplotlib.pyplot.tight_layout()
matplotlib.pyplot.savefig("attention.png")