
import torch

from lec_4_pytorch.model_GPT2.config import token_dimensions, head_size


class AttentionHead(torch.nn.Module):
    def __init__(self, token_dimensions: int = token_dimensions, head_size: int = head_size):
        super().__init__()
        # We set bias to false because default value for Linear is True like in nn, z = x @ W + b
        self.key = torch.nn.Linear(token_dimensions, head_size, bias=False)
        self.query = torch.nn.Linear(token_dimensions, head_size, bias=False)
        self.value = torch.nn.Linear(token_dimensions, head_size, bias=False)

        # Mask which stes future lookups infinite so words will learn to predict without cheating, like knowing future words
        mask = torch.full((token_dimensions, token_dimensions), float("-inf")).triu(diagonal=1)

        # makes self.mask a tensor that belongs to the module, so it moves with the model.
        self.register_buffer("mask", mask)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # This in forwarding input into processing query matrix with input like: input @ weight.transpose
        # one could also write Q = self.query.forward(input), but this is cleaner and some stuff could break, not for this tho
        Q = self.query(input)
        K = self.key(input)
        V = self.value(input)

        # scaling for later
        d_k = Q.shape[-1]

        score = (Q @ K.transpose(-2, -1)) / (d_k**0.5)
        
        return self.query


attention = AttentionHead()