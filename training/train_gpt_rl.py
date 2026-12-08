"""Assignment 5, step 2: post-train the GPT with reinforcement learning.

Two stages, the order the Module 11 slides describe (SFT, then RL):
  1. cold start: 20 supervised steps on example answers, so the format shows up
     in some samples (without it the policy never samples "question" and RL stalls)
  2. RL: the Module 11 policy-gradient loop, rewarded by `format_reward`

Goal format: every answer starts with "that is a great question" and ends with
"let me know if you have any other questions" (lowercase, no punctuation, because
the GPT's vocabulary has neither).

    python -m training.train_gpt      # first, the base model
    python -m training.train_gpt_rl --epochs 300
"""
import argparse
import copy
import json
import random

import torch

from helper_lib.model import get_model
from helper_lib.text_data import encode, load_monte_cristo, load_vocab, tokenize
from helper_lib.trainer import (FormatEnvironment, FormatPolicy, evaluate_format, make_format_examples,
                                sft_cold_start, train_format_rl)

BASE_WEIGHTS = "app/weights/gpt_monte_cristo.pth"
VOCAB_PATH = "app/weights/gpt_vocab.json"
RL_WEIGHTS = "app/weights/gpt_rl_format.pth"

# Questions the policy practices on during RL
TRAIN_PROMPTS = [
    "who is the count of monte cristo",
    "why was the young sailor sent to prison",
    "what did the old priest tell him",
    "where is the treasure hidden",
    "who betrayed the young man",
    "what happened at the marriage feast",
    "how did he escape from the prison",
    "why does the count want revenge",
    "what is the name of the ship",
    "where did the count live in paris",
    "who is the father of albert",
    "what did the old man say",
    "why did the king fear napoleon",
    "how much money did the count have",
    "what happened to the poor prisoner",
    "who wrote the letter",
    "where did the smugglers take him",
    "why did villefort burn the letter",
    "what does the count think of love",
    "what did the baron want",
]
# Questions never seen during RL, to check that the format generalizes
HELDOUT_PROMPTS = [
    "where did the young woman go",
    "why did the count come to rome",
    "how did the prisoner die",
    "what is the secret of the island",
    "who is the mother of albert",
    "what did danglars write",
]


def show(label, scores):
    print(f"{label:34s}", json.dumps({k: round(v, 3) for k, v in scores.items()}), flush=True)


def main(epochs=300, lr=1e-4, cold_start_steps=20, group_size=16, prompts_per_epoch=4,
         kl_coef=0.02, baseline=True, seed=0):
    torch.manual_seed(seed)
    random.seed(seed)
    vocab, inv_vocab = load_vocab(VOCAB_PATH)
    train_ids = [encode(p.split(), vocab) for p in TRAIN_PROMPTS]
    heldout_ids = [encode(p.split(), vocab) for p in HELDOUT_PROMPTS]
    env = FormatEnvironment(vocab, inv_vocab, num_envs=group_size)

    model = get_model("GPT")
    model.load_state_dict(torch.load(BASE_WEIGHTS, map_location="cpu"))
    model.eval()
    show("base GPT (held-out questions):", evaluate_format(FormatPolicy(model, None, None, env, []), heldout_ids))

    # Stage 1: cold start
    if cold_start_steps > 0:
        corpus_ids = encode(tokenize(load_monte_cristo()), vocab)
        examples = make_format_examples(train_ids, corpus_ids, vocab, seed=seed)
        sft_cold_start(model, examples, steps=cold_start_steps)
        show("after cold start (held-out):", evaluate_format(FormatPolicy(model, None, None, env, []), heldout_ids))

    # Stage 2: RL. The frozen copy is the reference for the KL penalty.
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    policy = FormatPolicy(model, ref_model, optimizer, env, train_ids,
                          prompts_per_epoch=prompts_per_epoch, baseline=baseline, kl_coef=kl_coef)
    history = train_format_rl(policy, epochs=epochs, checkpoint_path=RL_WEIGHTS)

    show("after RL (training questions):", evaluate_format(policy, train_ids))
    after = evaluate_format(policy, heldout_ids)
    show("after RL (held-out questions):", after)

    torch.save(model.state_dict(), RL_WEIGHTS)
    print("saved", RL_WEIGHTS)
    return history, after


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--cold-start-steps", type=int, default=20)
    parser.add_argument("--kl-coef", type=float, default=0.02)
    parser.add_argument("--no-baseline", action="store_true")
    args = parser.parse_args()
    main(epochs=args.epochs, lr=args.lr, cold_start_steps=args.cold_start_steps,
         kl_coef=args.kl_coef, baseline=not args.no_baseline)
