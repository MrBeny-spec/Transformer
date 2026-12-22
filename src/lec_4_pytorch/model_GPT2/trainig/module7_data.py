import torch

import os
import numpy
from pathlib import Path

from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset

from lec_4_pytorch.model_GPT2.config import positional_context_length
from lec_4_pytorch.model_GPT2.main import tokenizer


DATA_DIR = Path(__file__).parent.parent / "data"



def prepare(split: str) -> Path:
  
    path = DATA_DIR / f"wikitext103_{split}.bin"

    # skip download + tokenizing
    if path.exists():
        return path
    
    # This downloads WikiText-103 from the Hugging Face Hub and caches it on disk, split only takes like training data or validdation data
    dataset = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
    str_tok = "".join(dataset["text"])
    tok_list = tokenizer.encode(str_tok)
    numpy.array(tok_list, dtype=numpy.uint16).tofile(path)
    return path

class WikiText103(Dataset):

    def __init__(self, train_data_p: Path, positional_context_length: int = positional_context_length):
        super().__init__()
        # This opens that file as if it were a NumPy array, without loading it into RAM.
        self.train_data = numpy.memmap(train_data_p, dtype=numpy.uint16, mode="r")
        self.positional_context_length = positional_context_length

    # Minus one because last token can never be an input. It has no next token to be the answer.
    # And this needs to be set so Dataset knows how many sample batches are there
    def __len__(self):
        return (len(self.train_data) - 1) // self.positional_context_length


    def __getitem__(self, index):
        local_index = index * self.positional_context_length
        data_chunk = self.train_data[local_index : local_index + self.positional_context_length + 1]
        data_chunk = torch.from_numpy(data_chunk.astype(numpy.int64))
        print(data_chunk)
        return data_chunk[:-1], data_chunk[1:]
    
pre = WikiText103(prepare("train"))
val = WikiText103(prepare("validation"))
pre.__getitem__(10)
val.__getitem__(10)