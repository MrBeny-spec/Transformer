
import tiktoken

# GPT-2 Tokenizer, this vocabv (token -> map)
class GPT2Tokenizer:
    def __init__(self):
        self.enc_vocab = tiktoken.get_encoding("gpt2")
        self.vocab_size = self.enc_vocab.n_vocab

    def encode(self, text):
        return self.enc_vocab.encode_ordinary(text) # ignores special tokens in text

    def decode(self, ids):
        return self.enc_vocab.decode(ids)


tokenizer = GPT2Tokenizer()



    













