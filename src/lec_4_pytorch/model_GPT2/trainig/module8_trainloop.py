import torch
import time

from torch.utils.data import DataLoader


from lec_4_pytorch.model_GPT2.config import batch_size, device, CHECKPOINT_PATH
from lec_4_pytorch.model_GPT2.core.module1_tokenizer import GPT2Tokenizer
from lec_4_pytorch.model_GPT2.core.module6_GPT import GPT
from lec_4_pytorch.model_GPT2.trainig.module7_data import WikiText103, prepare
from lec_4_pytorch.model_GPT2.core.helper_functions import save_model, ask_yes_no


def get_dataloaders(tokenizer: GPT2Tokenizer) -> tuple[DataLoader, DataLoader]:
    data_train = WikiText103(prepare("train", tokenizer))
    data_test = WikiText103(prepare("validation", tokenizer))
    train_dataloader = DataLoader(data_train, batch_size=batch_size, shuffle=True, drop_last=True)
    test_dataloader = DataLoader(data_test, batch_size=batch_size, shuffle=False)
    return train_dataloader, test_dataloader

def train_model(dataloader: DataLoader, model: GPT, loss_fn, optimizer, question_time: int) -> bool:
    size = len(dataloader.dataset)
    model.train()
    last_question_time = time.time()
    for batch, (X, true_value) in enumerate(dataloader):
        X, true_value = X.to(device), true_value.to(device)

        prediction = model(X)
        loss = loss_fn(prediction.view(-1, prediction.size(-1)), true_value.view(-1))

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()


        if batch % 100 == 0:
            loss, current = loss.item(), (batch + 1) * len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")

        if time.time() - last_question_time >= question_time:
            save_model(model, CHECKPOINT_PATH)
            print(f"  saved checkpoint at batch {batch}")
            
            # I set this to True becuase of Kaggle, background checks, so it wont ask
            if not ask_yes_no(f"An {time.time() - last_question_time} seconds passed. Continue training?", True): 
                return False
            last_question_time = time.time()   

    return True


def test_model(dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()
    test_loss, correct = 0, 0
    with torch.no_grad():
        for X, true_value in dataloader:
            X, true_value = X.to(device), true_value.to(device)
            prediction = model(X)
            test_loss += loss_fn(prediction.view(-1, prediction.size(-1)), true_value.view(-1)).item()
            correct += (prediction.argmax(-1) == true_value).type(torch.float).sum().item()
    test_loss /= num_batches
    correct /= size * true_value.size(1)
    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")