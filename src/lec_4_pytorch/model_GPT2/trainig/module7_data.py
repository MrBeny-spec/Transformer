import torch

from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset

from lec_4_pytorch.model_GPT2.main import tokenizer




def prepare(split: str):
    # This downloads WikiText-103 from the Hugging Face Hub and caches it on disk
    dataset = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
    str_tok = "".join(dataset["train"]["text"])
    tok_list = tokenizer.encode(str_tok)


class WikiText103(Dataset):

    def __init__(self):
        super().__init__()

    def __getitem__(self, index):

        return super().__getitem__(index)