
import torch
from torch import Module


from lec_4_pytorch.model_GPT2.config import token_dimensions, head_size


class Head(torch.nn.Module):
    def __init__(self, token_dimensions: int = token_dimensions, head_size: int = head_size):
        super().__init__()
        # We set bias to false because default value for Linear is True like in nn, z = x @ W + b
        self.key = torch.nn.Linear(token_dimensions, head_size, bias=False)
        self.query = torch.nn.Linear(token_dimensions, head_size, bias=False)
        self.value = torch.nn.Linear(token_dimensions, head_size, bias=False)

        # MASK BLOCK
        

    def forward():
        ...