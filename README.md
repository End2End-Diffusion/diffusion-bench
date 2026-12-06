<h1>
  <img src="assets/diffusionbench-logo.png" alt="DiffusionBench logo" width="44" align="top">
  diffusion-bench
</h1>

```text
##############################################################################
#                                                                            #
#   ____  _  __  __           _                            .-----------.     #
#  |  _ \(_)/ _|/ _|_   _ ___(_) ___  _ __                 |           |     #
#  | | | | | |_| |_| | | / __| |/ _ \| '_ \                | ░▒▓█▓▒░▒▓ |     #
#  | |_| | |  _|  _| |_| \__ \ | (_) | | | |               | ▒▓█████▓▒ |     #
#  |____/|_|_| |_|  \__,_|___/_|\___/|_| |_|               | ▓███████▓ |     #
#                                                          |     ↓     |     #
#   ____                  _                                | █████████ |     #
#  | __ )  ___ _ __   ___| |__                             | ▓███████▓ |     #
#  |  _ \ / _ \ '_ \ / __| '_ \                            | ▒▓█████▓▒ |     #
#  | |_) |  __/ | | | (__| | | |                           |           |     #
#  |____/ \___|_| |_|\___|_| |_|                           '-----------'     #
#                                                                            #
#           Because ImageNet evaluation alone is no longer enough!           #
#                                                                            #
##############################################################################
```


[![Arxiv](https://img.shields.io/badge/arXiv-2606.24888-b31b1b.svg?style=for-the-badge)](https://arxiv.org/abs/2606.24888) [![GitHub](https://img.shields.io/badge/diffusion--bench-000000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/End2End-Diffusion/diffusion-bench) [![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/diffusion-bench) [![Discord](https://img.shields.io/badge/Join_our_discord-5865F2?style=for-the-badge&logo=discord&logoColor=white)](https://discord.gg/jh5Bz8uHEr) [![Blog](https://img.shields.io/badge/Blog-105864?style=for-the-badge&logo=readthedocs&logoColor=white)](https://end2end-diffusion.github.io/diffusion-bench/)

## News

> 🎉 **New: 1B GPIC T2I checkpoints.** MMDiT-Single (1.27B) with a Qwen3.5-4B text encoder + refiner on `FLUX.2-VAE`, trained on GPIC: 100K steps at 256px, then 50K more at 512px. The checkpoints are on [HuggingFace](https://huggingface.co/diffusion-bench) and their `training/` + `sampling/` configs are in the repo; prepare the data with `scripts/prepare_gpic.py`.

> 🎉 **New: 512-res T2I checkpoints.** We've released pretrained 512×512 T2I models on three VAEs: `Qwen-Image-VAE`, `E2E-Qwen-Image-VAE`, and `FLUX.2-VAE`; trained at batch size 1024 for 10 epochs on BLIP3o (pretrained-only, no SFT). The checkpoints and training logs are on [HuggingFace](https://huggingface.co/diffusion-bench), and their `training/` + `sampling/` configs are now in the repo; prepare the data with `scripts/prepare.py --data t2i-res512`.

> We have released a very **preliminary** technical report for DiffusionBench v0.1! We plan to update it heavily going forward, add new contributors/authors, and work with the community to make DiffusionBench more robust and better. Please join us!
>
> Please refer to [`docs/contributors.md`](docs/contributors.md) and [`docs/contributing.md`](docs/contributing.md) for further details.

This repo contains the unified codebase for DiffusionBench. It supports training and evaluation across different generation tasks (ImageNet, T2I, ...) through a single interface. Please see the sections below for the detailed structure. Come join us!

<p align="center">
  <img src="assets/gpic1b-samples-512.webp" alt="512px samples from the 1B GPIC model" width="100%">
  <br>
  <em><sub>Text-to-image samples at 512×512 from the 1B GPIC model (100K iterations at 256px, then 50K at 512px; CFG 6) trained with DiffusionBench.</sub></em>
</p>

## Quickstart

### Setup

```sh
# install uv project manager (if you don't already have it)
curl -LsSf https://astral.sh/uv/install.sh | sh

# install dependencies
uv sync

# prepare data
uv run python scripts/prepare.py --data {all,imagenet,t2i,t2i-res512,eval}

# optional: GPIC (100M permissive images) center-cropped to 256/512px, opt-in and large:
# raw shards (~13 TB) are streamed and deleted; output needs ~3.3 TB (256) + ~10.4 TB (512).
# Also prepares GPIC eval sets in data/gpic-{256,512}/eval/{val,test}: GPIC's 50K protocol captions with
# their images (GPIC's recipe: center crop + bicubic resize). --eval prepares only these. Reruns resume.
uv run python scripts/prepare_gpic.py --res 256 512

# download pretrained models
uv run hf download diffusion-bench/diffusion-bench --local-dir pretrained_models --exclude .gitattributes
# or only the LATEST checkpoints: 1B GPIC (256px 100k, 512px 50k)
uv run hf download diffusion-bench/diffusion-bench --local-dir pretrained_models \
  t2i/ckpts/t2i-mmditsingle-l28d1728hd72-flux2-vpred-gpic-qwen3.5-4b-refiner-100k.pt \
  t2i/ckpts/t2i-mmditsingle-l28d1728hd72-flux2-vpred-gpic-qwen3.5-4b-refiner-512res-50k.pt
```

### Training

Reproduction flow: **Stage 1 → Stage 2**. Set these environment variables first (used for the output directory and W&B logging):

```sh
export EXPERIMENT_NAME=<run-name>
export ENTITY=<wandb-entity>
export PROJECT=<wandb-project>
export WANDB_KEY=<key>
```

**Stage 1.** Train the RAE tokenizer:
```sh
uv run torchrun --standalone --nproc_per_node=8 \
    src/train_stage1.py \
    --config [STAGE1_CONFIG_PATH] \
    --results-dir results/stage1 --precision bf16 --compile --wandb
```

**Stage 2.** Train the diffusion model on VAE/RAE/Pixel space:
```sh
uv run torchrun --standalone --nproc_per_node=8 \
    src/train.py \
    --config [STAGE2_CONFIG_PATH] \
    --results-dir results/stage2 --precision bf16 --compile --wandb
```

### Evaluation

Stage 2 *training* configs run online evaluation during training (the `eval:` block). For standalone evaluation of a released checkpoint, use the **`sampling/`** configs — each embeds `stage_2.ckpt` (pointing into `pretrained_models/`) and the eval-time guidance, so the weights load automatically:
```sh
export EXPERIMENT_NAME=<run-name>

# stage 1 reconstruction (rFID/PSNR/SSIM/LPIPS)
uv run torchrun --nproc_per_node=8 src/offline_eval_stage1.py --config [STAGE1_CONFIG_PATH]

# stage 2 generation (FID/IS, GenEval/DPGBench/...)
uv run torchrun --nproc_per_node=8 src/offline_eval.py --config [STAGE2_CONFIG_PATH]
```

### Available Configs

```
configs/
├── stage1/
└── stage2/
    ├── training/
    │   ├── imagenet/
    │   └── t2i/
    └── sampling/
        ├── imagenet/
        └── t2i/
```

Stage 2 spans VAE (11), RAE (6), REG (4), and Pixel (3) families, identical across ImageNet and T2I. Swap any config between tasks with a single path change. The `sampling/` set mirrors `training/` but adds the trained checkpoint and eval-time guidance, so it runs offline eval directly.

For ImageNet, pick the CFG-off baseline (`[STAGE2_CONFIG_PATH].yaml`) or the per-model best-CFG variant (`[STAGE2_CONFIG_PATH]-cfg<scale>-t0.0-0.9.yaml`).

## Supported Methods

| Category | Methods |
|----------|---------|
| **Latent Space** | `Pixel Space` <br>`RAE` (30+ representation encoders): `DINOv2` `SigLIP2` `WebSSL` `PE` `LangPE` and more <br>`RAEv2` (30+ representation encoders): `DINOv2` `SigLIP2` `WebSSL` `PE` `LangPE` etc <br>`VAE` (10+ VAEs): `FLUX.2` `FLUX.1` `SD3.5` `VA-VAE` `E2E-VAE` and more |
| **Output Prediction** | `x-prediction` `v-prediction` |
| **Transport** | `Rectified-Flow` `MeanFlow` `Improved-MeanFlow` `Pixel-MeanFlow` `Drifting` |
| **Loss** | `Flow Matching` `REPA` `iREPA` |
| **Architecture** | `LightningDiT` `JiT` `DDT` `MMDiT-Single` <br>Timestep (`time_cond`): `in_context` tokens (default) or `adaln` (adaLN-single; not with MeanFlow) for `LightningDiT` and the `DDT` encoder (the `DDT` decoder is always adaLN). `MMDiT-Single` = `LightningDiT` + `adaln`. Text/class: in-context tokens |
| **Tasks** | `ImageNet`: class-conditional generation <br>`T2I`: text-to-image generation |
| **Text Conditioning** | `Qwen3` / `Qwen3.5` encoders, multi-layer features (`layers`, `feature_norm`, `system_prompt`) <br>`TextRefiner`: trainable cross-layer + token refiner |
| **Training Data** | `ImageNet` <br>`BLIP3o` (256/512) <br>`GPIC` (256/512) |
| **Evaluation** | ImageNet: `FID` `IS` <br>T2I: `GenEval` `GenEval2` `DPGBench` `GenAIBench` `VQAScore` `PRISM-Bench` `Qwen-Image-Bench` <br>GenOlympiad (`genolympiad`, Gemini judge via [`genolympiad_evaluator`](https://github.com/End2End-Diffusion/diffusionbench-evals/tree/main/genolympiad), needs `GEMINI_API_KEY`): `strict` `relaxed` `withheld` (%) and per-axis scores <br>FD ([`fd_evaluator`](https://github.com/End2End-Diffusion/diffusionbench-evals/tree/main/fd_evaluator)): `FID` `FD_<encoder>` `FDr6` `MIND`; without `reference_npz`, references are computed online from the eval set's images <br>GPIC protocol (`gpic-{256,512}`, `split: eval/val`): `fid` `fd_dinov2_cls` |
| **Training Backend** | `DDP` `FSDP [TODO]` |

## Compatibility

| | Status | Details |
|--|--------|---------|
| **Coding Agents** | Yes | Agent-compatible. See [`skills/`](skills/) for setup and workflow skills. |
| **AutoResearch** | [TODO] | AutoResearch integration is planned (not yet available). |

## Contributing

We welcome contributions! Please refer to [`docs/contributors.md`](docs/contributors.md) and [`docs/contributing.md`](docs/contributing.md) for further details.

## Acknowledgments
The codebase is built upon some amazing projects:
- [RAE](https://github.com/bytetriper/RAE)
- [RAEv2](https://github.com/nanovisionx/RAEv2)
- [REPA](https://github.com/sihyun-yu/REPA)
- [REPA-E](https://github.com/End2End-Diffusion/REPA-E)
- [JiT](https://github.com/LTH14/JiT)

We thank the authors for making their work publicly available.
