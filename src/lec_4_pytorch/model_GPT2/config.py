
# Hyperparameters

# FIRST INTRO: module2_embedding
# Number of dimensions for token
token_dimensions = 256

# FIRST INTRO: module2_embedding
# Look up the position instead of the token id, for positional embedding
# input ids after tokenization cannot be bigger that this number, it will casue error as in embedding.forward add static and positional tensors, but if static will have more ids that positional tensor rows it will crash as one can not add them
positional_context_length = 128

# FIRST INTRO: module3_attention
# another hyperparametr which sets this Q, K, V matrixes to this size (token_dimensions * head_size)
head_size = 64