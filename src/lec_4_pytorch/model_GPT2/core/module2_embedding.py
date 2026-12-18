import torch

from lec_4_pytorch.model_GPT2.config import positional_context_length, token_dimensions
from lec_4_pytorch.model_GPT2.core.module1_tokenizer import tokenizer


class InputEmbedding(torch.nn.Module):
    
    def __init__(self, tokenizer_size: int, token_dimensions: int, positional_context_length: int):
        super().__init__()
        # Alocation of vocab to matrix with tokenizer_size = number of rows, token_dimensions = number of columns
        self.static_embedding = torch.nn.Embedding(tokenizer_size, token_dimensions)

        # Alocation of position to matrix with positional_context_length = number of rows, token_dimensions = number of columns
        self.positional_embedding = torch.nn.Embedding(positional_context_length, token_dimensions)

        # We specifically set this.... It is default for embedding but to show that autograd will start from this part
        self.static_embedding.weight.requires_grad_(True)
        self.positional_embedding.weight.requires_grad_(True)

        # Make smaller init weight values, so it wont explode at start
        # Why exactly 0.02? vus its empirical value: CLAUDE: it worked well, and everyone copies it. xD
        torch.nn.init.normal_(self.static_embedding.weight, mean=0.0, std=0.02) 
        torch.nn.init.normal_(self.positional_embedding.weight, mean=0.0, std=0.02) 

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        # This will take dimension of last dimension, like this ids can be tensor of batches so last element is how many tokens per sequence.... 
        T = ids.shape[-1] 

        # .device: where the tensor lives, pytoch feature, CPU or GPU, it can be defined before training .to("cpu")/ .to("cuda")
        # this also creates new input tensor everytime, one could create it just once at the init level, but for learning purpose i think this is better
        positionals = torch.arange(T, device = ids.device) 
        return self.static_embedding(ids) + self.positional_embedding(positionals)

embedding = InputEmbedding(tokenizer.vocab_size, token_dimensions, positional_context_length)
