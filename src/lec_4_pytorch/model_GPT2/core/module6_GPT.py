
import torch

from lec_4_pytorch.model_GPT2.config import n_blocks, token_dimensions
from lec_4_pytorch.model_GPT2.core.module2_embedding import InputEmbedding
from lec_4_pytorch.model_GPT2.core.module4_multihead import MultiHead
from lec_4_pytorch.model_GPT2.core.module5_feedforward import FeedForward


class GPT(torch.nn.Module):

    def __init__(self, vocab_size: int):
        super().__init__()
        self.embedding = InputEmbedding(vocab_size)
        self.blocks = torch.nn.Sequential(*[torch.nn.Sequential(MultiHead(), FeedForward()) for _ in range(n_blocks)])
        self.layer_norm_final = torch.nn.LayerNorm(token_dimensions)
        self.final_output = torch.nn.Linear(token_dimensions, vocab_size, bias=False)

    def forward(self, input: torch.Tensor):
        return self.final_output(self.layer_norm_final(self.blocks(self.embedding(input))))


