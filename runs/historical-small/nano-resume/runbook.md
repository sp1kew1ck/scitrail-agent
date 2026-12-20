# Runbook

源码版本 `3adf61e154c3fe3fca428ad6bc3818b27a3b8291`

## Setup

Execute the training script using the static launch command: `python train.py config/train_shakespeare_char.py --n_layer=2 --init_from=resume`. This invocation targets the Shakespeare character dataset configuration and explicitly requests resuming from a previous checkpoint state.

证据（run.entry@1, run.launch@1） [train.py#L1-L40](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L1-L40), [train.py#L74-L80](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L74-L80), [train.py#L212-L218](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L212-L218)

## Configuration

The command overrides the global `n_layer` variable to 2 via the `--n_layer=2` argument. The `--init_from=resume` flag triggers checkpoint loading logic. These settings are processed by the configurator module, which updates global variables before model initialization begins.

证据（run.config@1, run.restores_checkpoint@1） [train.py#L74-L80](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L74-L80), [configurator.py#L40-L47](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/configurator.py#L40-L47), [train.py#L147-L172](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L147-L172)

## Outputs

Training artifacts, including checkpoints and logs, are written to the default output directory `out`. The system loads data batches using `get_batch` and updates model weights during the training loop. Checkpoint metadata is generated as part of the resume process.

证据（run.output@1, run.data@1） [train.py#L35-L35](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L35-L35), [train.py#L115-L131](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L115-L131)

- 工作目录 `.` · 验证级别 `static`
  argv ["python", "train.py", "config/train_shakespeare_char.py", "--n_layer=2", "--init_from=resume"]


## 目标行为核对

- Does this invocation load a checkpoint before constructing GPT? **`true`** · run.restores_checkpoint@1 · [train.py#L147-L172](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L147-L172)
