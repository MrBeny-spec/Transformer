import torch

from lec_4_pytorch.model_GPT2.core.module3_attention import AttentionHead
from lec_4_pytorch.model_GPT2.config import n_head, token_dimensions

class multiHead(torch.nn.Module):
    def __init__(self, n_head: int = n_head, token_dimensions: int = token_dimensions):
        super().__init__()
        assert token_dimensions % n_head == 0, f"token_dimensions ({token_dimensions}) must be divisible by n_head ({n_head})"
        self.multi_heads = torch.nn.ModuleList([AttentionHead() for _ in range(n_head)])
        self.w_out_proj = torch.nn.Linear(token_dimensions, token_dimensions, bias=False)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        outs = [head.forward(input) for head in self.multi_heads]
        out = torch.cat(outs, dim=-1)
        return self.w_out_proj(out)
        

    

