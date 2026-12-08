"""Assignment 5: answer a question with the base GPT or the RL post-trained GPT."""
from pathlib import Path

import torch

from helper_lib.generator import generate_answer
from helper_lib.model import GPT
from helper_lib.text_data import load_vocab, tokenize
from helper_lib.trainer import ANSWER_END

WEIGHTS_DIR = Path(__file__).parent / "weights"
WEIGHTS = {"base": WEIGHTS_DIR / "gpt_monte_cristo.pth", "rl": WEIGHTS_DIR / "gpt_rl_format.pth"}
VOCAB_PATH = WEIGHTS_DIR / "gpt_vocab.json"


class GPTAnswerer:
    """Loads one of the two GPTs once and writes answers word by word."""

    def __init__(self, variant: str = "rl", device: str = "cpu"):
        path = WEIGHTS[variant]
        if not path.exists() or not VOCAB_PATH.exists():
            raise FileNotFoundError(f"No GPT weights at {path} (or vocabulary at {VOCAB_PATH})")
        self.device = torch.device(device)
        self.vocab, self.inv_vocab = load_vocab(VOCAB_PATH)
        self.model = GPT(vocab_size=len(self.vocab)).to(self.device)
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.eval()

    def answer(self, question: str, temperature: float = 1.0, seed: int | None = None) -> dict:
        if seed is not None:
            torch.manual_seed(seed)
        words = generate_answer(self.model, self.vocab, self.inv_vocab, question,
                                temperature=temperature, stop_phrase=ANSWER_END, device=self.device)
        unknown = [w for w in tokenize(question) if w not in self.vocab]
        return {"answer": " ".join(words), "num_words": len(words), "unknown_words": unknown}
