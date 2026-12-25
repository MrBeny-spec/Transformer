import torch
from pathlib import Path

from lec_4_pytorch.model_GPT2.config import CHECKPOINT_PATH, device

def ask_yes_no(question: str) -> bool:
    """Ask until the user types Y or N. Returns True for Y."""
    while True:
        answer = input(f"{question} (Y/N): ").strip().upper()
        if answer in ("Y", "N"):
            return answer == "Y"
        print("Invalid input.")

def save_model(model, path: Path) -> None:
    torch.save(model.state_dict(), path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)


def load_model(model) -> bool:
    if not CHECKPOINT_PATH.exists():
        print("No saved model found.")
        return False  
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True))
    print("Model loaded.")
    return True
    