# Code Notes

源码版本 `3adf61e154c3fe3fca428ad6bc3818b27a3b8291`

## Implementation

The script `train.py` initializes a GPT model with `n_layer=5` via CLI override. It loads data using `np.memmap` and constructs int64 tensors. The training loop performs forward/backward passes, applying gradient clipping and optimizer steps. Checkpoints are saved to `out-shakespeare-char`. No checkpoint is restored as `init_from` defaults to scratch.

证据（run.entry@1, run.config@1, run.data@1, run.batch@1, run.model@1, run.loop@1, run.output@1, run.restores_checkpoint@1） [train.py#L41-L73](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L41-L73), [train.py#L74-L80](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L74-L80), [train.py#L212-L218](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L212-L218), [config/train_shakespeare_char.py#L1-L37](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/config/train_shakespeare_char.py#L1-L37), [train.py#L115-L131](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L115-L131), [train.py#L147-L172](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L147-L172), [train.py#L292-L309](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L292-L309), [config/train_shakespeare_char.py#L4-L4](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/config/train_shakespeare_char.py#L4-L4), [train.py#L285-L286](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L285-L286)

## Methodology

The model employs CausalSelfAttention, masking future positions to enforce autoregressive generation. The input embedding matrix is tied to the final vocabulary projection, reducing parameter count. The loss function is inferred as cross-entropy based on standard GPT practice, though explicit code evidence for the loss call is absent in the provided excerpts.

证据（run.method@1, run.loss@1） [model.py#L1-L39](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L1-L39), [model.py#L110-L139](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L110-L139), [train.py#L147-L172](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L147-L172)

## 论文方法与目标实现

1. Decoder self-attention masks future positions. · `active`
   论文出处 Attention Is All You Need §3.2.3 (https://arxiv.org/abs/1706.03762); Language Models are Unsupervised Multitask Learners §2.3 (https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
   实现证据（run.method@1） [model.py#L1-L39](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L1-L39)
2. The input embedding matrix is also used for the final vocabulary projection. · `active`
   论文出处 Attention Is All You Need §3.2.3 (https://arxiv.org/abs/1706.03762); Language Models are Unsupervised Multitask Learners §2.3 (https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
   实现证据（run.method@1） [model.py#L110-L139](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L110-L139)

1. The model uses CausalSelfAttention (e18), which implements the standard GPT decoder architecture where self-attention masks future positions to ensure autoregressive generation. 2. Line 138 in e19 explicitly ties the input embedding weight to the output projection weight: `self.transformer.wte.weight = self.lm_head.weight`.

## 目标行为核对

- Does this invocation load a checkpoint before constructing GPT? **`false`** · run.restores_checkpoint@1 · [train.py#L147-L172](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L147-L172)
