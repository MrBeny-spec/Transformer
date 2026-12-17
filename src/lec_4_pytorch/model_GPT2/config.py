
# Hyperparameters

# FIRST INTRO: module2_embedding
# Number of dimensions for token
token_dimensions = 256

# FIRST INTRO: module2_embedding
# Look up the position instead of the token id, for positional embedding
positional_context_length = 128

# FIRST INTRO: module3_attention
# another hyperparametr which sets this Q, K, V matrixes to this size (token_dimensions * head_size)
head_size = 64