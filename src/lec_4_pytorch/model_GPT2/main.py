import torch

from lec_4_pytorch.model_GPT2.config import (
    device,
)
from lec_4_pytorch.model_GPT2.core.module1_tokenizer import GPT2Tokenizer
from lec_4_pytorch.model_GPT2.core.module6_GPT import GPT
from lec_4_pytorch.model_GPT2.trainig.module8_trainloop import (
    get_dataloaders,
    test_model,
    train_model,
)

# print("Input string which will be put into transformer: ")
# input_string = "I still love her, but whatever right"
# print(input_string, "\n")

# Module 1 
tokenizer = GPT2Tokenizer()
# tok = torch.tensor([tokenizer.encode(input_string)]) 


if __name__ == "__main__":
    # print("Output after tokenization of said input is list of unique ids for input string: ")
    # print(tok, "\n")

    # Module 2
    # embedding = InputEmbedding(tokenizer.vocab_size, token_dimensions, positional_context_length)
    # emb = embedding(tok)
    # print("Output after embedding of said list of tokens: ")
    # print(emb, "\n")

    # Module 3
    # This module is part of multihead, so for single head we have only this part, but for multiple heads we call module 4
    # attention = AttentionHead() 
    # att = attention.forward(emb)
    # print("Output after attention of said embedding matrix: ")
    # print(att, "\n")

    # Module 4
    # multi_head = MultiHead()
    # m_head = multi_head(emb)
    # print("Output after multiple attentions of said embedding matrix: ")
    # print(m_head, "\n")

    # Module 5
    # feed_forward = FeedForward()
    # f_forward = feed_forward(m_head)

    # Module 6
    gpt = GPT(tokenizer.vocab_size).to(device)


    # Module 7-8
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(gpt.parameters(), lr=3e-4, weight_decay=0.1)
    train_dataloader, test_dataloader = get_dataloaders(tokenizer)
    epochs = 2
    for epoch in range(epochs):
        print(f"Epoch {epoch+1}\n-------------------------------")

        train_model(train_dataloader, gpt, loss_fn, optimizer)
        test_model(test_dataloader, gpt, loss_fn)
    print("Done!")