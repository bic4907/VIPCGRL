# VIPCGRL: Vision-Instructed Reinforcement Learning for Procedural Content Generation

Human-Aligned Procedural Level Generation Reinforcement Learning via Text-Level-Sketch Shared Representation.

In-Chang Baek<sup>*</sup>, Seoyoung Lee<sup>*</sup>, Sung-Hyun Kim, Geumhwan Hwang, KyungJoong Kim

<sub><sup>*</sup> Equal contribution.</sub>

IEEE Transactions on Games, in press. [Paper](https://arxiv.org/abs/2508.09860)

![VIPCGRL architecture](./instruct_rl/architecture.png)

VIPCGRL extends PCGRL with multimodal intent conditioning and a human-alignment reward. Instead of training a policy only against hand-designed control metrics, VIPCGRL learns a shared representation of text instructions, level states, and sketches, then uses that representation to guide policy optimization toward levels that better match human design intent.

The main idea is simple from an RL perspective: keep the PCGRL policy loop, but give the agent a richer condition signal and an auxiliary reward computed in a learned embedding space. The encoder is trained with quadruple contrastive learning across modalities and human-AI styles, and the policy receives an embedding-similarity reward that encourages generated levels to move closer to human-designed references.

In experiments, VIPCGRL improves human-likeness over CPCGRL and IPCGRL baselines while preserving controllability across text, state, and sketch conditions.

## ⚙️ Installation

The project is designed around Python 3.11.

```bash
conda create -n vipcgrl python=3.11
conda activate vipcgrl
pip install -r requirements.txt
```

If you are running on GPU, make sure your local JAX installation matches your CUDA setup. The pinned requirements include CPU-compatible `jax` and `jaxlib`; CUDA-specific packages may need to be installed separately depending on your machine.

Optional Weights & Biases logging is controlled by the Hydra config. Leave `wandb_key` unset to run without W&B.

## 📦 Data

### 📝 Instruction Data

Instruction CSV files are stored under [`instruct/sub_condition`](instruct/sub_condition):

| Variant | Path |
| --- | --- |
| Human + AI style instructions | [`instruct/sub_condition/humanai/scn-1_se-whole.csv`](instruct/sub_condition/humanai/scn-1_se-whole.csv) |
| BERT-style instructions | [`instruct/sub_condition/bert/scn-1_se-whole.csv`](instruct/sub_condition/bert/scn-1_se-whole.csv) |

Most training and evaluation commands accept one of these instruction splits:

```text
scn-1_se-1
scn-1_se-2
scn-1_se-3
scn-1_se-4
scn-1_se-5
scn-1_se-whole
```

### 🖼️ Level and Sketch Data

The VIPCGRL encoder expects matching folders under `dataset/numpy` and `dataset/sketch`. Folder names are generated from instruction text by lowercasing it, removing periods, and replacing spaces with underscores.

| Modality | Path |
| --- | --- |
| NumPy arrays | [`dataset/numpy`](dataset/numpy) |
| Rendered images | [`dataset/png`](dataset/png) |
| Sketch images | [`dataset/sketch`](dataset/sketch) |

Rendered level images can be translated into sketch-style data with [`sketch_style_transfer/translater.ipynb`](sketch_style_transfer/translater.ipynb).

Some configs default to `./human_dataset`. If you are using the dataset included in this repository, pass the path explicitly, for example:

```bash
python train_clip.py img_data_path=./dataset
```

## 🚀 Reproduce VIPCGRL

The VIPCGRL pipeline has two main stages:

1. Train the text-level-sketch shared encoder.
2. Train and evaluate the RL policy with the frozen encoder.

The commands below use the dataset included in this repository. If your copy uses a different dataset location, replace `./dataset` with that path.

### 1. 🧠 Train the Shared Encoder

VIPCGRL first trains a multimodal encoder over text instructions, level states, and sketches. The paper setting uses 100 epochs and batch size 128.

```bash
python train_clip.py \
  batch_size=128 \
  n_epochs=100 \
  img_data_path=./dataset \
  instruct=scn-1_se-whole \
  encoder.model=cnnclip
```

Encoder checkpoints are saved under the experiment directory in `saves/`. Use the generated `ckpts` directory as `encoder.ckpt_path` in the next step.

Example:

```bash
ENCODER_CKPT=saves/<encoder-experiment-name>/ckpts
```

### 2. 🎮 Train the VIPCGRL Policy

Replace `<INSTRUCTION>` with one of the instruction split names listed above, such as `scn-1_se-1` or `scn-1_se-whole`.

The command below enables the similarity reward used by VIPCGRL and loads the frozen shared encoder:

```bash
python train.py \
  overwrite=True \
  instruct=<INSTRUCTION> \
  n_envs=500 \
  seed=0 \
  encoder.model=cnnclip \
  encoder.ckpt_path=$ENCODER_CKPT \
  use_sim_reward=True \
  SIM_COEF=30 \
  human_demo_path=./dataset
```

For a full paper-scale run, set the total timestep budget explicitly:

```bash
python train.py \
  overwrite=True \
  instruct=<INSTRUCTION> \
  n_envs=500 \
  seed=0 \
  total_timesteps=10000000 \
  encoder.model=cnnclip \
  encoder.ckpt_path=$ENCODER_CKPT \
  use_sim_reward=True \
  SIM_COEF=30 \
  human_demo_path=./dataset
```

### 3. 📊 Evaluate VIPCGRL

VIPCGRL can be evaluated with three conditioning modalities:

```text
text
state
sketch
```

Run evaluation once per modality:

```bash
python eval.py \
  instruct=<INSTRUCTION> \
  n_envs=100 \
  seed=0 \
  encoder.model=cnnclip \
  encoder.ckpt_path=$ENCODER_CKPT \
  use_sim_reward=True \
  SIM_COEF=30 \
  human_demo_path=./dataset \
  eval_human_demo_path=./dataset \
  reevaluate=True \
  eval_instruct=scn-1_se-whole \
  eval_modality=<EVAL_MODALITY>
```

Evaluation outputs are saved inside the corresponding experiment directory under `saves/`.

## 🧪 Baselines

Use these commands when reproducing comparison experiments against CPCGRL and IPCGRL.

### CPCGRL

CPCGRL uses vector control and raw observations:

```bash
python train.py \
  overwrite=True \
  instruct=<INSTRUCTION> \
  n_envs=500 \
  seed=0 \
  vec_cont=True \
  raw_obs=True
```

Evaluate CPCGRL:

```bash
python eval.py \
  instruct=<INSTRUCTION> \
  n_envs=100 \
  seed=0 \
  vec_cont=True \
  raw_obs=True \
  reevaluate=True
```

### IPCGRL

Train the IPCGRL encoder:

```bash
python train_encoder.py batch_size=128
```

Then train the IPCGRL policy with the encoder checkpoint:

```bash
IPCGRL_ENCODER_CKPT=saves/<ipcgrl-encoder-experiment-name>/ckpts

python train.py \
  overwrite=True \
  instruct=<INSTRUCTION> \
  n_envs=500 \
  seed=0 \
  encoder.model=mlp \
  encoder.ckpt_path=$IPCGRL_ENCODER_CKPT
```

Evaluate IPCGRL:

```bash
python eval.py \
  instruct=<INSTRUCTION> \
  n_envs=100 \
  seed=0 \
  encoder.model=mlp \
  encoder.ckpt_path=$IPCGRL_ENCODER_CKPT \
  reevaluate=True
```

## 📚 Citation

If you use this codebase, please cite:

```bibtex
@article{baek2025human,
  title={Human-Aligned Procedural Level Generation Reinforcement Learning via Text-Level-Sketch Shared Representation},
  author={Baek, In-Chang and Lee, Seoyoung and Kim, Sung-Hyun and Hwang, Geumhwan and Kim, KyungJoong},
  journal={arXiv preprint arXiv:2508.09860},
  year={2025}
}
```
