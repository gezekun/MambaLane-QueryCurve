# Lightweight Lane Detection with Mamba and Query-Wise Independent Curve Regression

Official PyTorch implementation of **Lightweight Lane Detection with Mamba and Query-Wise Independent Curve Regression**, featuring a Spatial Mamba Encoder, switchable Mamba / Query SA+FFN Decoder, and Query-Wise Independent Curve Head.

## Installation

1. Create a Python environment and install PyTorch (with CUDA) matching your GPU:

```bash
conda create -n mambalane python=3.10 -y
conda activate mambalane
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

2. Install [`mamba-ssm`](https://github.com/state-spaces/mamba) (and `causal-conv1d` if required by your CUDA toolkit):

```bash
pip install causal-conv1d mamba-ssm --no-build-isolation
```

3. Install the remaining dependencies:

```bash
pip install -r requirements.txt
```

## Model Zoo & Configurations

Pretrained checkpoints (`*.pkl`, pure `state_dict` files) are available on **GitHub Releases**. Download them and place them under `./release_weights/`.

| Dataset | Variant | Decoder | Config | Checkpoint | Input Size | Params | GMACs | Reported Metric |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **TuSimple** | Full M2 | Mamba (Self + FFN) | `config/TuSimple_Full_M2.json` | `TuSimple_Full_M2.pkl` (`seed=3407`, best seed) | `360 × 640` | 11.31M | 8.51 | Acc **96.56%**, FP 0.0257, FN 0.0291 *(3-seed mean: 96.50 ± 0.05%)* |
| **TuSimple** | Deployment Variant *(recommended)* | Query SA + FFN | `config/TuSimple_SA_Decoder.json` | `TuSimple_SA_Decoder.pkl` (`seed=42`) | `360 × 640` | 11.27M | 8.51 | Acc **96.53%**, FP 0.0267, FN 0.0295 *(482.0 FPS RTX; 44.6 FPS Orin E2E)* |
| **CULane** | Full M2 | Mamba (Self + FFN) | `config/CULane_Full_M2.json` | `CULane_Full_M2.pkl` (`seed=42`) | `295 × 820` | 11.31M | 9.08 | Total F1 **71.42%**, Normal 89.23%, Cross FP 1239 *(3-seed mean: 71.79 ± 0.38%)* |
| **CULane** | Deployment Variant *(recommended)* | Query SA + FFN | `config/CULane_SA_Decoder.json` | `CULane_SA_Decoder.pkl` (`seed=42`) | `295 × 820` | 11.27M | 9.08 | Total F1 **71.66%**, Normal 89.37%, Cross FP 1335 *(44.9 FPS Orin E2E)* |

> **Checkpoint Provenance Note:** Across the three independent TuSimple Full M2 runs (mean **96.50 ± 0.05%**, FP 0.0252 ± 0.0010, FN 0.0289 ± 0.0005), the Model Zoo releases the highest-scoring `seed=3407` checkpoint (**96.56%**, FP 0.0257, FN 0.0291). In the paper's controlled diagnostics, the single-seed scan-direction baseline uses `seed=42` (**96.45%**, FP 0.0240, FN 0.0292), and the query-slot specialization and evaluation-time permutation tests (Table 5 & Online Resource 1 Tables S7–S8) evaluate the archival median run (**96.50%**, FP 0.0258, FN 0.0283). On CULane, three-seed Full M2 scores are 71.4246% (`seed=42`, released), 72.1894% (`seed=3407`), and 71.7449% (`seed=2026`), giving mean **71.79 ± 0.38%** (71.7863% before two-decimal rounding). For practical deployment on $N_q=7$ queries, the order-invariant **Query SA + FFN** decoder is recommended.

## Training & Evaluation

Before running training or evaluation, update `system.data_dir` in the corresponding `config/*.json` to point to your local dataset directory (`/path/to/TuSimple` or `/path/to/CULane`).

### Training

```bash
# TuSimple
python train.py TuSimple_Full_M2 --threads 4
python train.py TuSimple_SA_Decoder --threads 4

# CULane
python train.py CULane_Full_M2 --threads 4
python train.py CULane_SA_Decoder --threads 4
```

Checkpoints are saved under `./cache/nnet/<CONFIG_NAME>/`.

### Evaluation

Using a downloaded release checkpoint (`--weights`):

```bash
# TuSimple
python test.py TuSimple_Full_M2 --weights ./release_weights/TuSimple_Full_M2.pkl --modality eval --split testing
python test.py TuSimple_SA_Decoder --weights ./release_weights/TuSimple_SA_Decoder.pkl --modality eval --split testing

# CULane (generates .lines.txt predictions for the official CULane evaluator)
python test.py CULane_Full_M2 --weights ./release_weights/CULane_Full_M2.pkl --modality eval --split testing --fast --batch 16 --workers 4
python test.py CULane_SA_Decoder --weights ./release_weights/CULane_SA_Decoder.pkl --modality eval --split testing --fast --batch 16 --workers 4
```

To evaluate a checkpoint saved during training at iteration `500000`, replace `--weights ...` with `--testiter 500000`.
