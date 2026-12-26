import torch

from pathlib import Path

CHECKPOINT_DIR = Path(__file__).parent / "model_checkpoint"
CHECKPOINT_DIR.mkdir(exist_ok=True)
CHECKPOINT_PATH = CHECKPOINT_DIR / "model_checkpoint.pt"



device = "cuda" if torch.cuda.is_available() else "cpu"

# Hyperparameters

# FIRST INTRO: module2_embedding
# Number of dimensions for token
token_dimensions: int = 128

# FIRST INTRO: module2_embedding
# Look up the position instead of the token id, for positional embedding
# input ids after tokenization cannot be bigger that this number, it will casue error as in embedding.forward add static and positional tensors, but if static will have more ids that positional tensor rows it will crash as one can not add them
positional_context_length: int = 64

# FIRST INTRO: module3_attention
# another hyperparametr which sets this Q, K, V matrixes to this size (token_dimensions * head_size)
head_size: int = 32

# FIRST INTRO: module4_multihead
# This sets how many heads we want one accualy wants to have head size = token_dimensions / n_head 
n_head: int = 4

# FIRST INTRO: module6_GPT
# This sets number of block, pairs of multihead and forward layers
n_blocks = 4

# FIRST INTRO: module8_trainloop
# This sets number of block, pairs of multihead and forward layers
batch_size = 32

# FIRST INTRO: module8_trainloop
# This sets how much time has to pass before it ask you if you want to continue
question_time = 28800
