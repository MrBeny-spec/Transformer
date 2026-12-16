
import tiktoken

# GPT-2 Tokenizer, this vocabv (token -> map)
# use instead of gpt3 vocab somehting else for exampel bigger: cl100k_base or o200k_base
class GPT2Tokenizer:
    def __init__(self):
        self.enc_vocab = tiktoken.get_encoding("gpt2")
        self.vocab_size = self.enc_vocab.n_vocab

    def encode(self, text: str) -> list[int]:
        return self.enc_vocab.encode_ordinary(text) # ignores special tokens in text

    def decode(self, ids: int) -> str:
        return self.enc_vocab.decode(ids)


tokenizer = GPT2Tokenizer()



    













