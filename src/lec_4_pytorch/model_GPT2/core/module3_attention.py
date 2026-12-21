
import torch

from lec_4_pytorch.model_GPT2.config import (
    head_size,
    positional_context_length,
    token_dimensions,
)


class AttentionHead(torch.nn.Module):
    mask: torch.Tensor          # tells pyright what register_buffer creates

    def __init__(self, token_dimensions: int = token_dimensions, head_size: int = head_size, context_length: int = positional_context_length):
        super().__init__()
        # We set bias to false because default value for Linear is True like in nn, z = x @ W + b
        # Basicaly one takes input this is matrix of tokens and their fingerprints and we then forward such input throu one linear layer, so making head unique, if we didnt have this every head would be same
        self.key = torch.nn.Linear(token_dimensions, head_size, bias=False)
        self.query = torch.nn.Linear(token_dimensions, head_size, bias=False)
        self.value = torch.nn.Linear(token_dimensions, head_size, bias=False)

        # Mask which stes future lookups infinite so words will learn to predict without cheating, like knowing future words
        # torch.full creates full matrix with -inf, triu is making triangle out of this matrix, where diagonal 0 would be -inf elements also on diagonal, but we need only elements above diagonal
        mask = torch.full((context_length, context_length), float("-inf")).triu(diagonal=1)

        # makes self.mask a tensor that belongs to the module, so it moves with the model. Like model = to("cuda") for example
        self.register_buffer("mask", mask)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # This in forwarding input into processing query matrix with input like: input @ weight.transpose
        # one could also write Q = self.query.forward(input), but this is cleaner and some stuff could break, not for this tho
        Q = self.query(input)
        K = self.key(input)
        V = self.value(input)

        # scaling for later
        d_k = Q.shape[-1]

        # if input is lower than context length (here it is: positional_context_length) then we need to add mask with just this shape and not whole generetad one which is on positional_context_length x positional_context_length
        seq_len = input.shape[-2]
        assert seq_len <= self.mask.shape[0], f"sequence length {seq_len} > context length {self.mask.shape[0]}"

        score = (Q @ K.transpose(-2, -1)) / (d_k**0.5)

        # torch tensor, this mask, implement __getitem__ so that [:seq_len, :seq_len] slices both dimensions and it works, in normla python it would casue error.
        score = score + self.mask[:seq_len, :seq_len]

        # we apply softmax on score matrix rows, if 1 it would be sowftmax on columns
        # softmax is e^score / sum of e^score, so e^-inf is zero so rows are like 1, 1/2 1/2, 1/3 1/3 1/3, .... and so on on first call, like thats okey 
        weight = torch.nn.functional.softmax(score, dim=-1)

        self.last_weight = weight.detach()

        return weight @ V


