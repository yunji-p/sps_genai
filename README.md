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
