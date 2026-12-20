# Runbook

源码版本 `3adf61e154c3fe3fca428ad6bc3818b27a3b8291`

## Setup

Execute the training script using the standard Python interpreter. The command `python train.py` initiates the process from the current directory. No special launchers like `torchrun` are required for this static single-GPU execution mode. Ensure the repository is checked out at the specified revision to maintain consistency with the observed behavior.

证据（run.entry@1, run.launch@1） [train.py#L1-L40](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L1-L40), [train.py#L74-L80](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L74-L80), [train.py#L212-L218](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L212-L218)

## Configuration

The invocation loads `config/train_shakespeare_char.py`. While the default `n_layer` is 6, the command-line argument `--n_layer=3` overrides this global variable. The configurator logic explicitly applies command-line arguments to update the settings, resulting in an effective `n_layer` value of 3 for this run. This override mechanism ensures the specific integer focus is respected.

证据（run.defaults@1, run.config@1） [config/train_shakespeare_char.py#L1-L28](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/config/train_shakespeare_char.py#L1-L28), [configurator.py#L40-L47](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/configurator.py#L40-L47)

## Outputs

The training process initializes a new model from scratch, as `init_from` is set to 'scratch', bypassing checkpoint restoration. Upon completion, the system saves the model state to `out/ckpt.pt`. The default output directory is `out`, and the checkpoint file is written directly to this location. No prior checkpoints are loaded or modified during this specific execution path.

证据（run.restores_checkpoint@1, run.output@1） [train.py#L41-L73](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L41-L73), [train.py#L138-L165](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L138-L165), [train.py#L283-L309](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L283-L309)

- 工作目录 `.` · 验证级别 `static`
  argv ["python", "train.py", "config/train_shakespeare_char.py", "--n_layer=3"]


## 目标行为核对

- Does this invocation load a checkpoint before constructing GPT? **`false`** · run.restores_checkpoint@1 · [train.py#L41-L73](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L41-L73), [train.py#L138-L165](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L138-L165)
