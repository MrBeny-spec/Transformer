import torch
import sys
import os

from lec_4_pytorch.model_GPT2.config import device, CHECKPOINT_PATH, question_time
from lec_4_pytorch.model_GPT2.core.module1_tokenizer import GPT2Tokenizer
from lec_4_pytorch.model_GPT2.core.module6_GPT import GPT
from lec_4_pytorch.model_GPT2.trainig.module8_trainloop import get_dataloaders, test_model, train_model
from lec_4_pytorch.model_GPT2.core.module9_askingloop import model_talking

from lec_4_pytorch.model_GPT2.core.helper_functions import ask_yes_no, save_model, load_model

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

    print(f"Torch is using {torch.get_num_threads()} number of threads")
    print(f"System has {os.cpu_count()} number of threads")   

    if ask_yes_no("Do you want to train model? "):
        if ask_yes_no("Do you want to load model? "):
            load_model(gpt)

        loss_fn = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(gpt.parameters(), lr=3e-4, weight_decay=0.1)
        train_dataloader, test_dataloader = get_dataloaders(tokenizer)
        epochs = 1
        try:
            for epoch in range(epochs):
                print(f"Epoch {epoch+1}\n-------------------------------")
                finished = train_model(train_dataloader, gpt, loss_fn, optimizer, question_time)
                test_model(test_dataloader, gpt, loss_fn)
                if not finished:
                    break
        except KeyboardInterrupt:
            print("\nStopped by user.")
        finally:
            save_model(gpt, CHECKPOINT_PATH)
            print("Model saved.")


    if ask_yes_no("Do you Want to talk to model? "):
        if not load_model(gpt):
            sys.exit()

        model_talking(gpt, tokenizer)
