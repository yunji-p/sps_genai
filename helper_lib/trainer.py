import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from helper_lib.generator import langevin_sample

def train_gan(model, data_loader, criterion, optimizer, device="cpu", epochs=10):
    """Train a GAN. `optimizer` is a (generator_optimizer, discriminator_optimizer) pair."""
    opt_gen, opt_disc = optimizer
    model.to(device)
    model.train()
    generator, discriminator = model.generator, model.discriminator

    for epoch in range(1, epochs + 1):
        d_running = g_running = 0.0

        for real, _ in data_loader:
            real = real.to(device)
            batch = real.size(0)
            ones = torch.ones(batch, 1, device=device)
            zeros = torch.zeros(batch, 1, device=device)

            # 1. discriminator: score real high, score fake low
            noise = torch.randn(batch, model.z_dim, device=device)
            fake = generator(noise)
            loss_d = criterion(discriminator(real), ones) \
                   + criterion(discriminator(fake.detach()), zeros)
            opt_disc.zero_grad()
            loss_d.backward()
            opt_disc.step()

            # 2. generator: label its own fakes as real
            loss_g = criterion(discriminator(fake), ones)
            opt_gen.zero_grad()
            loss_g.backward()
            opt_gen.step()

            d_running += loss_d.item()
            g_running += loss_g.item()

        batches = len(data_loader)
        print(f"epoch {epoch:2d}/{epochs}  "
              f"D {d_running / batches:.4f}  G {g_running / batches:.4f}", flush=True)

    return model


# ---------------------------------------------------------------------------
# Assignment 4: Energy model
# ---------------------------------------------------------------------------

class Buffer:
    """Keeps recent Langevin samples so each walk can resume instead of restarting."""

    def __init__(self, img_shape=(3, 32, 32), max_size=8192, device="cpu"):
        self.img_shape = img_shape
        self.max_size = max_size
        self.device = device
        self.examples = [self._random_images(1) for _ in range(128)]

    def _random_images(self, n):
        return torch.rand((n, *self.img_shape), device=self.device) * 2 - 1

    def sample_new_exmps(self, model, batch_size, steps, step_size, noise):
        n_new = np.random.binomial(batch_size, 0.05)                    # about 5% fresh noise
        new_imgs = self._random_images(n_new)
        old_imgs = torch.cat(random.choices(self.examples, k=batch_size - n_new), dim=0)
        inp_imgs = torch.cat([new_imgs, old_imgs], dim=0)

        new_samples = langevin_sample(model, inp_imgs, steps, step_size, noise)

        self.examples = list(torch.split(new_samples, 1, dim=0)) + self.examples
        self.examples = self.examples[: self.max_size]
        return new_samples


def train_ebm(model, data_loader, optimizer, device="cpu", epochs=10, alpha=0.1,
              steps=60, step_size=10.0, noise=0.005, save_path=None, sample_dir=None):
    """Contrastive divergence: push energy down on real images, up on Langevin samples."""
    model.to(device)
    buffer = Buffer(device=device)

    for epoch in range(1, epochs + 1):
        start = time.time()
        totals = {"loss": 0.0, "cdiv": 0.0, "real": 0.0, "fake": 0.0}

        for real_imgs, _ in data_loader:
            real_imgs = real_imgs.to(device)
            real_imgs = (real_imgs + noise * torch.randn_like(real_imgs)).clamp(-1.0, 1.0)

            fake_imgs = buffer.sample_new_exmps(model, real_imgs.size(0), steps, step_size, noise)

            model.train()
            out = model(torch.cat([real_imgs, fake_imgs], dim=0))
            real_out, fake_out = torch.split(out, [real_imgs.size(0), fake_imgs.size(0)], dim=0)

            cdiv_loss = real_out.mean() - fake_out.mean()
            reg_loss = alpha * (real_out.pow(2).mean() + fake_out.pow(2).mean())
            loss = cdiv_loss + reg_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
            optimizer.step()

            totals["loss"] += loss.item()
            totals["cdiv"] += cdiv_loss.item()
            totals["real"] += real_out.mean().item()
            totals["fake"] += fake_out.mean().item()

        n = len(data_loader)
        print(f"epoch {epoch:2d}/{epochs}  " +
              "  ".join(f"{k} {v / n:+.4f}" for k, v in totals.items()) +
              f"  {time.time() - start:.0f}s", flush=True)

        if save_path:
            torch.save(model.state_dict(), save_path)
        if sample_dir:
            os.makedirs(sample_dir, exist_ok=True)
            newest = torch.cat(buffer.examples[:64], dim=0)
            save_image((newest + 1) / 2, f"{sample_dir}/ebm_epoch_{epoch:02d}.png", nrow=8)

    return model


# ---------------------------------------------------------------------------
# Assignment 4: Diffusion model
# ---------------------------------------------------------------------------

def train_diffusion(model, data_loader, optimizer, loss_fn, device="cpu", epochs=10,
                    save_path=None, sample_dir=None):
    """Noise a batch to random times, have the UNet predict that noise, update the EMA copy."""
    model.to(device)

    for epoch in range(1, epochs + 1):
        start = time.time()
        model.network.train()
        running = 0.0

        for images, _ in data_loader:
            images = model.normalize(images.to(device))
            noises = torch.randn_like(images)

            diffusion_times = torch.rand(images.size(0), 1, 1, 1, device=device)
            noise_rates, signal_rates = model.schedule(diffusion_times)
            noisy_images = signal_rates * images + noise_rates * noises

            pred_noises, _ = model.denoise(noisy_images, noise_rates, signal_rates, training=True)
            loss = loss_fn(pred_noises, noises)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            model.update_ema()

            running += loss.item()

        print(f"epoch {epoch:2d}/{epochs}  loss {running / len(data_loader):.4f}"
              f"  {time.time() - start:.0f}s", flush=True)

        if save_path:
            torch.save(model.state_dict(), save_path)
        if sample_dir:
            os.makedirs(sample_dir, exist_ok=True)
            samples = model.generate(64, diffusion_steps=20)
            save_image(samples, f"{sample_dir}/diffusion_epoch_{epoch:02d}.png", nrow=8)

    return model


# ---------------------------------------------------------------------------
# Assignment 5: GPT next-word training (Module 8 practical, Section 9)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_gpt(model, loader, criterion, device, max_batches=40):
    """Average next-word cross-entropy on a held-out loader."""
    model.eval()
    total, n = 0.0, 0
    for i, (inputs, targets) in enumerate(loader):
        if i >= max_batches:
            break
        logits, _ = model(inputs.to(device))
        total += criterion(logits.reshape(-1, logits.size(-1)), targets.to(device).reshape(-1)).item()
        n += 1
    model.train()
    return total / max(n, 1)


def train_gpt(model, train_loader, val_loader, optimizer, criterion, device="cpu",
              total_steps=2000, eval_every=250):
    """Train for `total_steps` optimizer steps on next-word prediction."""
    model.to(device)
    model.train()
    history = {"step": [], "train_loss": [], "val_step": [], "val_loss": []}
    running, step, start = [], 0, time.time()

    while step < total_steps:
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            logits, _ = model(inputs)
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running.append(loss.item())
            step += 1
            if step % 25 == 0:
                avg = float(np.mean(running[-25:]))
                history["step"].append(step)
                history["train_loss"].append(avg)
            if step % eval_every == 0 or step == total_steps:
                val = evaluate_gpt(model, val_loader, criterion, device)
                history["val_step"].append(step)
                history["val_loss"].append(val)
                print(f"step {step:5d}/{total_steps}  train {history['train_loss'][-1]:.3f}  "
                      f"val {val:.3f} (ppl {np.exp(val):.1f})  {time.time() - start:.0f}s", flush=True)
            if step >= total_steps:
                break
    return history


# ---------------------------------------------------------------------------
# Assignment 5: RL post-training so answers follow a fixed format
#
# Follows the Module 11 notebook (Module_11_ReinforcementLearningAndLLM.ipynb):
# the state is the text so far, the action is the next word, the reward arrives
# only when the episode ends, and the policy is updated with the simplest policy
# gradient (Spinning Up): loss = -(log-prob x weight).mean(), weight = R(tau).
# ---------------------------------------------------------------------------

ANSWER_START = "that is a great question".split()
ANSWER_END = "let me know if you have any other questions".split()


def _longest_run(words, phrase):
    """Longest k such that phrase[:k] appears as a contiguous run inside words."""
    best = 0
    for i in range(len(words)):
        k = 0
        while k < len(phrase) and i + k < len(words) and words[i + k] == phrase[k]:
            k += 1
        best = max(best, k)
    return best


def format_reward(response, start=ANSWER_START, end=ANSWER_END, min_body=3):
    """Score a finished answer (list of words), shaped like Module 11's `shaped_reward`.

    +2 for every opening word in place, counted from the first word until the first miss
    +2 for every closing word in place, counted from the last word backward until the
       first miss (or, if longer, the longest run of the closing phrase after the opening)
    +50 if the full format is there (opening, at least `min_body` words, closing at the very end)
    -10 otherwise
    """
    n_start = 0
    while n_start < len(start) and n_start < len(response) and response[n_start] == start[n_start]:
        n_start += 1
    body = response[len(start):]
    n_tail = 0
    while n_tail < len(end) and n_tail < len(body) and body[-1 - n_tail] == end[-1 - n_tail]:
        n_tail += 1
    n_end = max(n_tail, _longest_run(body, end))
    body_len = len(response) - len(start) - len(end)
    complete = n_start == len(start) and n_tail == len(end) and body_len >= min_body
    reward = 2.0 * n_start + 2.0 * n_end + (50.0 if complete else -10.0)
    return reward, {"start_words": n_start, "end_words": n_end,
                    "ends_with_closing": n_tail == len(end), "complete": complete}


def make_format_examples(prompt_ids, corpus_ids, vocab, per_prompt=8, body_range=(3, 8), seed=0):
    """Cold-start answers: question + opening + a random stretch of the novel + closing."""
    rng = random.Random(seed)
    start_ids = [vocab[w] for w in ANSWER_START]
    end_ids = [vocab[w] for w in ANSWER_END]
    examples = []
    for prompt in prompt_ids:
        for _ in range(per_prompt):
            n = rng.randint(*body_range)
            i = rng.randrange(len(corpus_ids) - n)
            body = [t for t in corpus_ids[i:i + n] if t > 1]       # skip <PAD>/<UNK>
            examples.append((prompt, start_ids + body + end_ids))
    return examples


def sft_cold_start(model, examples, steps=20, lr=3e-4, batch_size=16, device="cpu"):
    """A few supervised steps on example answers (the "cold start" before RL).

    Only the answer words count in the loss. The aim is to make the format reachable
    (sometimes sampled), so RL has successes to reinforce; RL does the rest.
    """
    model.to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for step in range(1, steps + 1):
        batch = random.sample(examples, batch_size)
        width = max(len(p) + len(a) for p, a in batch)
        x = torch.zeros(batch_size, width - 1, dtype=torch.long)
        y = torch.zeros(batch_size, width - 1, dtype=torch.long)       # 0 = ignored
        for row, (prompt, answer) in enumerate(batch):
            seq = prompt + answer
            x[row, :len(seq) - 1] = torch.tensor(seq[:-1])
            y[row, len(prompt) - 1:len(seq) - 1] = torch.tensor(answer)
        logits, _ = model(x.to(device))
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.to(device).reshape(-1),
                               ignore_index=0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 10 == 0 or step == 1:
            print(f"cold start step {step:3d}/{steps}  loss {loss.item():.3f}", flush=True)
    model.eval()
    return model


class FormatEnvironment:
    """A batch of `num_envs` answers to the same question, written one word at a time.

    Like the Module 11 Environment: `reset` sets the starting state, `step` appends the
    chosen word, and the reward is 0 on every step except the last one, which returns
    `format_reward` for the whole answer. An answer ends when it finishes the closing
    phrase or when prompt + answer fill the model's 30-word context window.
    """

    def __init__(self, vocab, inv_vocab, num_envs, max_total_len=30, end=ANSWER_END):
        self.inv_vocab = inv_vocab
        self.num_envs = num_envs
        self.max_total_len = max_total_len
        self.end_ids = torch.tensor([vocab[w] for w in end])

    def reset(self, prompt_ids):
        self.prompt_len = len(prompt_ids)
        self.state = torch.tensor([prompt_ids] * self.num_envs, dtype=torch.long)
        self.done = torch.zeros(self.num_envs, dtype=torch.bool)
        return self.state

    def words(self, row):
        """The answer written in env `row`, without the padding added after it ended."""
        return [self.inv_vocab[int(i)] for i in self.state[row, self.prompt_len:] if int(i) != 0]

    def step(self, actions):
        """actions: (num_envs,) word ids. Finished answers get <PAD>, masked out of the loss."""
        actions = torch.where(self.done, torch.zeros_like(actions), actions)
        self.state = torch.cat([self.state, actions.unsqueeze(1)], dim=1)
        k = len(self.end_ids)
        if self.state.size(1) - self.prompt_len >= k:
            closed = (self.state[:, -k:] == self.end_ids).all(dim=1)
        else:
            closed = torch.zeros(self.num_envs, dtype=torch.bool)
        full = self.state.size(1) >= self.max_total_len
        newly_done = ~self.done & (closed | full)
        rewards = torch.zeros(self.num_envs)
        for row in newly_done.nonzero().flatten().tolist():
            rewards[row] = format_reward(self.words(row))[0]
        self.done |= newly_done
        return self.state, rewards, self.done.clone()


def masked_logits(logits, temperature=1.0):
    """Never pick <PAD> (0) or <UNK> (1); -inf makes them impossible after softmax."""
    logits = logits.clone()
    logits[..., 0] = float("-inf")
    logits[..., 1] = float("-inf")
    return logits / temperature


class FormatPolicy:
    """The Module 11 `Policy` class, adapted to the GPT.

    get_action      sample the next word from the GPT (no gradient needed while acting)
    compute_loss    -(log-prob x weight).mean(), the simplest policy-gradient loss
    train_one_epoch play a batch of episodes, weight every action by its episode's
                    return R(tau), and take one gradient step

    Three changes from the notebook, each explained in the README:
      1. the loss uses every action's log-prob (the notebook passes only the last one)
      2. baseline=True compares each answer with the other answers to the same
         question: weight = (R - group mean) / group std, so it says "better or worse
         than usual" (the baseline idea from the Module 9 practical, scaled as GRPO does)
      3. kl_coef > 0 subtracts a penalty for drifting away from the model RL started
         from, as RLHF does, so the words between the two phrases still read like Dumas
    """

    def __init__(self, model, ref_model, optimizer, env, prompt_ids, prompts_per_epoch=4,
                 baseline=True, kl_coef=0.0):
        self.model = model
        self.ref_model = ref_model
        self.optimizer = optimizer
        self.env = env
        self.prompt_ids = prompt_ids
        self.prompts_per_epoch = prompts_per_epoch
        self.baseline = baseline
        self.kl_coef = kl_coef
        self.device = next(model.parameters()).device

    @torch.no_grad()
    def get_action(self, obs):
        logits, _ = self.model(obs.to(self.device))
        probs = F.softmax(masked_logits(logits[:, -1]), dim=-1)
        return torch.multinomial(probs, 1).squeeze(1).cpu()

    def action_log_probs(self, model, sequences, prompt_len):
        """log pi(a_t | s_t) for every answer word, in one forward pass (the causal mask
        makes this equal to the log-probs at sampling time)."""
        logits, _ = model(sequences.to(self.device))
        logp_all = F.log_softmax(masked_logits(logits[:, prompt_len - 1:-1]), dim=-1)
        actions = sequences[:, prompt_len:].to(self.device)
        logp = logp_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1)     # (B, T)
        return logp.masked_fill(actions == 0, 0.0)    # padding after the end: log(0) -> 0

    def compute_loss(self, logp, weights, mask):
        return -(logp * weights * mask).sum() / mask.sum()

    def rollout(self, prompt_ids):
        obs = self.env.reset(prompt_ids)
        returns = torch.zeros(self.env.num_envs)
        done = torch.zeros(self.env.num_envs, dtype=torch.bool)
        while not done.all():
            act = self.get_action(obs)
            obs, rew, done = self.env.step(act)
            returns += rew
        return obs, returns

    def train_one_epoch(self):
        self.model.eval()     # dropout off: the policy that acts is the policy we differentiate
        batch_logp, batch_weights, batch_mask, batch_rets, batch_info = [], [], [], [], []
        for idx in random.sample(range(len(self.prompt_ids)), self.prompts_per_epoch):
            prompt = self.prompt_ids[idx]
            seqs, returns = self.rollout(prompt)
            P = len(prompt)
            mask = (seqs[:, P:] != 0).float()        # finished episodes are padded with <PAD>
            batch_info += [format_reward(self.env.words(row))[1] for row in range(seqs.size(0))]

            logp = self.action_log_probs(self.model, seqs, P)
            shaped = returns.clone()
            if self.kl_coef > 0:
                with torch.no_grad():
                    ref_logp = self.action_log_probs(self.ref_model, seqs, P)
                    kl = ((logp.detach() - ref_logp).cpu() * mask).sum(1)
                shaped = shaped - self.kl_coef * kl
            if self.baseline:      # better or worse than the other answers to the same question
                weights = (shaped - shaped.mean()) / (shaped.std() + 1e-6)
            else:
                weights = shaped
            # the weight for each log-prob(a|s) is the episode's (baselined) return R(tau)
            batch_weights.append(weights.unsqueeze(1).expand_as(mask))
            batch_logp.append(logp)
            batch_mask.append(mask)
            batch_rets.append(returns)

        T = max(m.size(1) for m in batch_mask)
        pad = lambda t: F.pad(t, (0, T - t.size(1)))
        logp = torch.cat([pad(t) for t in batch_logp])
        weights = torch.cat([pad(t) for t in batch_weights]).to(self.device)
        mask = torch.cat([pad(t) for t in batch_mask]).to(self.device)

        self.optimizer.zero_grad()
        loss = self.compute_loss(logp, weights, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()
        return loss.item(), torch.cat(batch_rets), batch_info, mask.sum(1).cpu()


@torch.no_grad()
def evaluate_format(policy, prompt_ids):
    """Play one group of answers per prompt; return the share that follow the format."""
    rows = []
    for prompt in prompt_ids:
        _, returns = policy.rollout(prompt)
        for row in range(policy.env.num_envs):
            words = policy.env.words(row)
            info = format_reward(words)[1]
            rows.append((returns[row].item(), info, len(words)))
    n = len(rows)
    return {
        "mean_return": sum(r for r, _, _ in rows) / n,
        "starts_right": sum(i["start_words"] == len(ANSWER_START) for _, i, _ in rows) / n,
        "ends_right": sum(i["ends_with_closing"] for _, i, _ in rows) / n,
        "full_format": sum(i["complete"] for _, i, _ in rows) / n,
        "mean_length": sum(l for _, _, l in rows) / n,
    }


def train_format_rl(policy, epochs=500, log_every=25, checkpoint_path=None):
    """The Module 11 training loop: one policy-gradient step per epoch."""
    history = {"epoch": [], "mean_return": [], "full_format": [], "loss": []}
    start = time.time()
    for epoch in range(1, epochs + 1):
        loss, rets, info, _ = policy.train_one_epoch()
        history["epoch"].append(epoch)
        history["mean_return"].append(rets.mean().item())
        history["full_format"].append(sum(i["complete"] for i in info) / len(info))
        history["loss"].append(loss)
        if epoch % log_every == 0 or epoch == 1:
            recent = slice(-log_every, None)
            print(f"epoch {epoch:4d}  loss {loss:8.3f}  "
                  f"return {np.mean(history['mean_return'][recent]):6.2f}  "
                  f"full format {np.mean(history['full_format'][recent]):5.1%}  "
                  f"{time.time() - start:.0f}s", flush=True)
        if checkpoint_path and epoch % 100 == 0:
            torch.save(policy.model.state_dict(), checkpoint_path)
    return history
