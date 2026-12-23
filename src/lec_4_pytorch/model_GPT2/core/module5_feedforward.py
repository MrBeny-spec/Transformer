import torch

from lec_4_pytorch.model_GPT2.config import token_dimensions


class FeedForward(torch.nn.Module):

    def __init__(self, token_dimensions: int = token_dimensions):
        super().__init__()
        
        self.layer_norm = torch.nn.LayerNorm(token_dimensions)
        
        self.fully_connected_first = torch.nn.Linear(token_dimensions, 4 * token_dimensions)
        self.gelu = torch.nn.GELU()
        self.fully_connected_second = torch.nn.Linear(4 * token_dimensions, token_dimensions)


    def forward(self, input: torch.Tensor) -> torch.Tensor:
        norm_input = self.layer_norm(input)
        return input + self.fully_connected_second(self.gelu(self.fully_connected_first(norm_input)))
        

    