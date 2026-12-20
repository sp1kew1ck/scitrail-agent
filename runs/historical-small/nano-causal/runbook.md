# Runbook

源码版本 `3adf61e154c3fe3fca428ad6bc3818b27a3b8291`

## Setup

Execute the training script from the repository root. The command `python train.py config/train_shakespeare_char.py --n_layer=5` initializes the environment. It loads the specified configuration file and applies the command-line override for the layer count. No checkpoint restoration occurs, as the default initialization mode is scratch.

证据（run.entry@1, run.launch@1, run.restores_checkpoint@1） [train.py#L41-L73](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L41-L73), [train.py#L74-L80](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L74-L80), [train.py#L212-L218](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L212-L218), [config/train_shakespeare_char.py#L1-L37](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/config/train_shakespeare_char.py#L1-L37), [train.py#L283-L309](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L283-L309), [train.py#L147-L172](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L147-L172)

## Configuration

The effective `n_layer` value is 5. Although the config file `train_shakespeare_char.py` defines `n_layer` as 6, the explicit CLI argument `--n_layer=5` overrides this setting. The default value in `train.py` is 12, but it is superseded by the loaded configuration and subsequent CLI override.

证据（run.config@1, run.defaults@1） [config/train_shakespeare_char.py#L1-L37](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/config/train_shakespeare_char.py#L1-L37), [train.py#L41-L73](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L41-L73)

## Outputs

Training artifacts are persisted to the directory `out-shakespeare-char`. This path is defined in the configuration file. The script writes model checkpoints to this location during execution. Evaluation metrics are logged to standard output, while external logging services like WandB are disabled in this configuration.

证据（run.output@1） [config/train_shakespeare_char.py#L4-L4](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/config/train_shakespeare_char.py#L4-L4), [train.py#L285-L286](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L285-L286)

- 工作目录 `.` · 验证级别 `static`
  argv ["python", "train.py", "config/train_shakespeare_char.py", "--n_layer=5"]


## 目标行为核对

- Does this invocation load a checkpoint before constructing GPT? **`false`** · run.restores_checkpoint@1 · [train.py#L147-L172](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L147-L172)
