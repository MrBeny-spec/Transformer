import torch

from lec_4_pytorch.model_GPT2.core.module1_tokenizer import GPT2Tokenizer
from lec_4_pytorch.model_GPT2.core.module6_GPT import GPT
from lec_4_pytorch.model_GPT2.config import device, positional_context_length

# This decorator tunr off gradient tracking, its not needed for trained model
@torch.no_grad()
def model_talking(model: GPT, tokenizer: GPT2Tokenizer, max_tokens: int = 60) -> None:
    model.eval()
    print("Ask me somehting. And to exit for not just CTRL + C.")
    temperature = 0.8
    try:
        while True:
            question = input("> ")
            if not question.strip():
                continue
            tok = torch.tensor([tokenizer.encode(question)], device = device)
            for _ in range(max_tokens):
                # Run model and take only last positional_context_length tokens, so it wont overflow
                logits = model(tok[:, -positional_context_length:])

                # Scores to probabilities 
                probs = torch.softmax(logits[:, -1, :] / temperature, dim = -1)

                # Pick one token at random, weighted by probability
                next_id = torch.multinomial(probs, num_samples=1)

                # This adds the new token into sequence
                tok = torch.cat([tok, next_id], dim=1)                        
                word = tokenizer.decode([next_id.item()])
                print(word, end="", flush=True)                              

                if word.strip() in (".", "!", "?"):
                    break
            print("\n")
    except KeyboardInterrupt:
        print("\nBye!")