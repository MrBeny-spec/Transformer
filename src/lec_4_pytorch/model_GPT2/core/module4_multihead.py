import torch

from lec_4_pytorch.model_GPT2.config import n_head, token_dimensions
from lec_4_pytorch.model_GPT2.core.module3_attention import AttentionHead


class MultiHead(torch.nn.Module):
    def __init__(self, n_head: int = n_head, token_dimensions: int = token_dimensions):

        super().__init__()

        # For residual 
        self.layer_norm = torch.nn.LayerNorm(token_dimensions)
        
        # number of head times attention block size has to give same dimension as token dimensions
        assert token_dimensions % n_head == 0, f"token_dimensions ({token_dimensions}) must be divisible by n_head ({n_head})"

        # This defines multiple heads, and they are put into module so they can be moved to GPU, like register buffer but this one is not constant and will be learnable param so it has to be in ModuleList
        self.multi_heads = torch.nn.ModuleList([AttentionHead() for _ in range(n_head)])

        # After creation of multiple heads we apply weights on said outputs
        self.w_out_proj = torch.nn.Linear(token_dimensions, token_dimensions, bias=False)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # we normalize input and we need to create new variable becuase we will add output of attentions to input, that is principle of residual
        norm_input = self.layer_norm(input)
        
        outs = [head(norm_input) for head in self.multi_heads]

        # torch.cat is joining tensors, and we need to make back token_dimensions x token_dimensions so we need to append outputs to column dimension, but with batches it can be not 2 so safest option is to use -1ň
        # We also add correection to input so this is main procedure for attention, like correction to input
        return input + self.w_out_proj(torch.cat(outs, dim=-1))
        


