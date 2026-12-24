# [One-Step Generation via Riemannian Wasserstein Gradient Flows](https://david-cripto.github.io/rwgf-project-page/)

<p align="center">
  <strong>By</strong><br>
  <a href="https://david-cripto.github.io/Bio-page/">David Li</a>,
  <a href="https://david3684.github.io/">Chanhyuk Lee</a>,
  <a href="https://sites.google.com/view/jaehoon-yoo/%ED%99%88">Jaehoon Yoo</a>,
  <a href="https://scholar.google.com/citations?user=UaRTbNoAAAAJ&amp;hl=en&amp;oi=ao">Nikita Gushchin</a>,
  <a href="https://flooreijkelboom.github.io/">Floor Eijkelboom</a>,<br>
  <a href="https://scholar.google.com/citations?user=_XE1LvQAAAAJ&amp;hl=en&amp;oi=ao">Eric Moulines</a>,
  <a href="https://scholar.google.com/citations?user=BqDhGJQAAAAJ&amp;hl=en&amp;oi=ao">Maxim Panov</a>,
  <a href="https://akorotin.netlify.app/">Alexander Korotin</a>,
  <a href="https://maga33.github.io/">Seunghoon Hong</a>,
  <a href="https://jw9730.github.io/">Jinwoo Kim</a>
</p>

<p align="center">
  <a href="https://david-cripto.github.io/rwgf-project-page/"><img src="https://img.shields.io/badge/Project-Page-blue.svg" alt="Project page"></a>
  <a href="https://openreview.net/forum?id=OsIiYKQl5s"><img src="https://img.shields.io/badge/OpenReview-ICLR%202027-8c1b13.svg" alt="OpenReview – ICLR 2027"></a>
  <a href="https://arxiv.org/abs/2610.04454"><img src="https://img.shields.io/badge/arXiv-2610.04454-b31b1b.svg" alt="arXiv"></a>
  <a href="https://www.alphaxiv.org/abs/2610.04454"><img src="https://img.shields.io/badge/alphaXiv-Discussion-e74c3c.svg" alt="alphaXiv discussion"></a>
  <a href="https://huggingface.co/kekchpek/models?search=R-WGF"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-ffcc4d.svg" alt="Hugging Face – Checkpoints"></a>
</p>

<p align="center">
  <a href="https://david-cripto.github.io/rwgf-project-page/"><img src="assets/teaser.png" width="90%" alt="The same three noise samples at the start, middle and end of training. Each triangle represents one word position. The red sample converges to Cats are cute."></a>
</p>

## What is R-WGF?

**R-WGF** turns noise into text, images or geometric data in **one forward pass**. We adapted [Drifting Models](https://arxiv.org/abs/2602.04770) and [W-Flow](https://arxiv.org/abs/2605.11755) for generative modeling on manifolds.

<p align="center">
  <a href="https://david-cripto.github.io/rwgf-project-page/assets/rwgf-video.mp4?v=5cadc148"><img src="https://david-cripto.github.io/rwgf-project-page/assets/rwgf-video-poster.jpg?v=a9a43bd8" width="90%" alt="Watch the R-WGF video overview, ICLR 2027"></a><br>
  <a href="https://david-cripto.github.io/rwgf-project-page/assets/rwgf-video.mp4?v=5cadc148"><strong>▶ Watch the video</strong> · 1:34 · 1080p60</a>
</p>

## Getting started

Use Python 3.11 or 3.12 and install PyTorch and torchvision for your device.

```bash
git clone https://github.com/David-cripto/R-WGF.git
cd R-WGF
python -m pip install -r requirements.txt
python sample.py lm1b --samples 4
```

The last command downloads our LM1B checkpoint and BERT tokenizer from Hugging Face, then prints four sequences without a prompt. Add `--device cpu` to try it on CPU.

## Checkpoints and results

| Dataset | Weights |
|---|---|
| LM1B | [Hugging Face 🤗](https://huggingface.co/kekchpek/R-WGF-Sinkhorn-LM1B) |
| CIFAR-10 | [Hugging Face 🤗](https://huggingface.co/kekchpek/R-WGF-Sinkhorn-CIFAR10) |
| Proline | [Hugging Face 🤗](https://huggingface.co/kekchpek/R-WGF-Manifolds/tree/main/proline) |
| RNA | [Hugging Face 🤗](https://huggingface.co/kekchpek/R-WGF-Manifolds/tree/main/rna) |
| Fisher | [Hugging Face 🤗](https://huggingface.co/kekchpek/R-WGF-Manifolds/tree/main/fisher) |
| Swiss Roll | [Hugging Face 🤗](https://huggingface.co/kekchpek/R-WGF-Manifolds/tree/main/swiss) |
| Synthetic SE(3)⁴ | [Hugging Face 🤗](https://huggingface.co/kekchpek/R-WGF-Manifolds/tree/main/se3x4) |
| ACRONYM | [Hugging Face 🤗](https://huggingface.co/kekchpek/R-WGF-Manifolds/tree/main/acronym) |

## Training

Training saves `best.safetensors` and `final.safetensors` in `outputs/<task>/`. To resume an interrupted run, repeat the training command with `--resume`.

### LM1B

Run `data.py` once on the training files from the One Billion Word Benchmark.

```bash
python data.py lm1b /path/to/training-monolingual.tokenized.shuffled/news.en-* --workers 8
python train.py lm1b
```

### CIFAR-10

`data.py` downloads CIFAR-10 automatically.

```bash
python data.py cifar10
python train.py cifar10
```

### Tori, rotations and rigid poses

The training script prepares the data automatically. Choose `proline` or `rna` for angles, `fisher` or `swiss` for rotations, or `se3x4` for four correlated poses.

```bash
python -m manifolds.train proline
```

### ACRONYM grasps

Follow the [ACRONYM setup and data preparation guide](grasp/) once, then train the grasp generator.

```bash
python -m grasp.train
```

Both `manifolds.train` and `grasp.train` use Sinkhorn by default. Add `--method mmd` or `--method kl` to change the objective.

### Multiple GPUs

For LM1B and CIFAR-10, use `torchrun` to train on 8 GPUs.

```bash
# LM1B
torchrun --standalone --nproc_per_node=8 train.py lm1b
```

```bash
# CIFAR-10
torchrun --standalone --nproc_per_node=8 train.py cifar10
```

## Sampling and evaluation

These examples use our released checkpoints. To use your own, pass `--weights path/to/model.safetensors` to either script.

### LM1B

```bash
python sample.py lm1b --samples 4
python evaluate.py lm1b
```

### CIFAR-10

Sampling saves images to `samples.png`. Run `python data.py cifar10` once before evaluation.

```bash
hf download kekchpek/R-WGF-Sinkhorn-CIFAR10 model.safetensors --local-dir outputs/cifar10/released
python sample.py cifar10 --weights outputs/cifar10/released/model.safetensors --samples 16
python evaluate.py cifar10 --weights outputs/cifar10/released/model.safetensors
```

### Tori, rotations and rigid poses

Sampling saves the generated tensors to `samples.pt`. Replace `proline` with `rna`, `fisher`, `swiss` or `se3x4` throughout the example.

```bash
hf download kekchpek/R-WGF-Manifolds proline/sinkhorn/seed0.safetensors --local-dir weights
python -m manifolds.sample proline --weights weights/proline/sinkhorn/seed0.safetensors --samples 16
python -m manifolds.evaluate proline --weights weights/proline/sinkhorn/seed0.safetensors
```

### ACRONYM grasps

After [preparing the objects](grasp/), sample 20 grasps for one object and save them to `grasps.npz`. Evaluation reports Success@20 and per-grasp success across the 200 test objects.

```bash
hf download kekchpek/R-WGF-Manifolds acronym/sinkhorn/seed0.safetensors --local-dir weights
python -m grasp.sample --weights weights/acronym/sinkhorn/seed0.safetensors --object 0
python -m grasp.evaluate --weights weights/acronym/sinkhorn/seed0.safetensors
```

## Citation

```bibtex
@inproceedings{li2027onestep,
  title={One-Step Generation via Riemannian Wasserstein Gradient Flows},
  author={Li, David and Lee, Chanhyuk and Yoo, Jaehoon and Gushchin, Nikita and
          Eijkelboom, Floor and Moulines, Eric and Panov, Maxim and
          Korotin, Alexander and Hong, Seunghoon and Kim, Jinwoo},
  booktitle={International Conference on Learning Representations},
  year={2027},
  url={https://openreview.net/forum?id=OsIiYKQl5s}
}
```

---

## Acknowledgements

Our implementation builds on [FLM](https://github.com/david3684/flm), [MDLM](https://github.com/kuleshov-group/mdlm), [DINOv2](https://github.com/facebookresearch/dinov2) and [Riemannian MeanFlow](https://github.com/haolsun/Riemannian_MeanFlow).

See the [FLM and MDLM license](LICENSE-UPSTREAM) and the [DINOv2 license](cifar10/LICENSE-DINOv2).
