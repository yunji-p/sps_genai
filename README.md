## Run with Docker
```bash
docker build -t sps-genai .
docker run --rm -p 8000:80 sps-genai
```
Docs: http://127.0.0.1:8000/docs

## Endpoints
| Method | Path | Body | Returns |
|---|---|---|---|
| POST | /generate | {"start_word": "bigram", "length": 5} | bigram-generated text |
| POST | /embedding | {"word": "king"} | 300-dim spaCy (en_core_web_md) vector |

`/embedding` accepts one word: multi-word input returns 400, words without a vector return 404.

## Image classification (Assignment 2)

`POST /classify` takes an image upload and returns its CIFAR-10 class
(airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck).

The model is the CNN in `app/cnn_model.py` (64x64x3 input, two conv/pool
blocks, FC 100, FC 10), trained with `python -m training.train_cnn`.
Trained weights are in `app/weights/cnn_cifar10.pth`.

    curl -X POST http://127.0.0.1:8000/classify -F "file=@cat.jpg"

## Handwritten digit generation (Assignment 3)

`POST /generate-image` takes a count and an optional seed and returns a PNG
grid of GAN-generated MNIST digits.

The model is the GAN in `helper_lib/model.py` (Generator: 100-d noise, Linear
to 7x7x128, two ConvTranspose2d blocks to 28x28, Tanh; Discriminator: two
Conv2d blocks with LeakyReLU(0.2), Linear to one score), returned by
`get_model("GAN")`. Training is `train_gan` in `helper_lib/trainer.py`,
sampling is `generate_samples` in `helper_lib/generator.py`.

Train with `python -m training.train_gan`. Trained generator weights are in
`app/weights/gan_mnist_generator.pth`.

    curl -X POST http://127.0.0.1:8000/generate-image \
      -H "Content-Type: application/json" \
      -d '{"num_images": 16, "seed": 42}' --output digits.png
## CIFAR-10 energy model and diffusion model (Assignment 4)

`POST /generate-diffusion` and `POST /generate-ebm` each return a PNG grid of
generated 32x32 CIFAR-10-style images.

Both models are in `helper_lib/model.py` and returned by `get_model`:

- `get_model("EBM")`: `EnergyModel`, four stride-2 convolutions with swish
  down to 2x2, then two linear layers to one energy per image (low = realistic).
  Trained by `train_ebm` in `helper_lib/trainer.py` with contrastive divergence:
  energy pushed down on real images and up on samples drawn with Langevin
  dynamics (`langevin_sample` in `helper_lib/generator.py`) from a replay buffer.
- `get_model("Diffusion")`: `DiffusionModel`, a UNet that predicts the noise in
  a noisy image, conditioned on a sinusoidal embedding of the noise variance,
  with an offset cosine schedule and an EMA copy of the weights used for
  generation. Trained by `train_diffusion` in `helper_lib/trainer.py`.
  Generation runs reverse diffusion from Gaussian noise.

Train with `python -m training.train_ebm` and `python -m training.train_diffusion`
(both accept `--epochs`). Weights are in `app/weights/ebm_cifar10.pth` and
`app/weights/diffusion_cifar10.pth`.

    curl -X POST http://127.0.0.1:8000/generate-diffusion \
      -H "Content-Type: application/json" \
      -d '{"num_images": 16, "seed": 42, "diffusion_steps": 20}' --output diffusion.png

    curl -X POST http://127.0.0.1:8000/generate-ebm \
      -H "Content-Type: application/json" \
      -d '{"num_images": 16, "seed": 42, "steps": 1000}' --output ebm.png

## GPT post-trained with RL to answer in a fixed format (Assignment 5)

`POST /answer` takes a question and returns the GPT's answer. The RL model
answers in this format (lowercase, no punctuation, because the GPT's vocabulary
has neither):

    that is a great question <a few words> let me know if you have any other questions

The model is the GPT from the Module 8 practical (`Module_8_Practical_GPT.ipynb`),
in `helper_lib/model.py` as `get_model("GPT")`: word-level, 10,000-word vocabulary,
30-word context, one Transformer block, 5,664,784 parameters, trained on
*The Count of Monte Cristo* (`helper_lib/text_data.py` downloads and cleans it).

Post-training follows the Module 11 notebook (`Module_11_ReinforcementLearningAndLLM.ipynb`):

- **Environment** (`FormatEnvironment` in `helper_lib/trainer.py`): the state is the
  question plus the answer so far, the action is the next word, and an episode ends
  when the answer finishes the closing phrase or fills the 30-word context.
- **Reward** (`format_reward`): shaped like Module 11's `shaped_reward`. +2 per opening
  word in place, +2 per closing word found in order, +50 for the full format (with at least
  3 words in between), -10 otherwise. Given only at the end of the episode.
- **Policy update** (`FormatPolicy`): Module 11's policy gradient, loss =
  -(log-prob x weight).mean() with every action weighted by its episode's return.
  Changes from the notebook: the loss uses every action's log-prob (the notebook
  passes only the last one); each return is compared with the other answers to the
  same question, (R - mean) / std, as in GRPO; and a small KL penalty keeps the
  model close to where RL started.
- **Cold start**: RL alone stalled. The base GPT gives "question" after "that is a
  great" a probability of about 1 in 7,000, so the policy never sampled the full
  opening and its reward plateaued at 10. Twenty supervised steps on example answers
  (`sft_cold_start`) make the format appear in some samples first, the SFT-then-RL
  order from the Module 11 slides (DeepSeek-R1 calls this a cold start).

Results on 6 held-out questions never used in training, 16 samples each:

| stage | starts right | ends right | full format |
|---|---|---|---|
| base GPT | 0% | 0% | 0% |
| after 20 cold-start steps | 47% | 27% | 9% |
| after 300 RL epochs | 98% | 98% | 96% |

Train with `python -m training.train_gpt` (base model, about 12 minutes on CPU) and
then `python -m training.train_gpt_rl` (cold start + RL, about 10 minutes on CPU).
Weights are in `app/weights/gpt_monte_cristo.pth` (base), `app/weights/gpt_rl_format.pth`
(after RL) and `app/weights/gpt_vocab.json`.

    curl -X POST http://127.0.0.1:8000/answer \
      -H "Content-Type: application/json" \
      -d '{"question": "who is the count of monte cristo", "model": "rl", "seed": 7}'

`model` is `"rl"` (default) or `"base"` to compare with the GPT before post-training.
Questions can be up to 13 words, so the answer still fits in the 30-word context.
