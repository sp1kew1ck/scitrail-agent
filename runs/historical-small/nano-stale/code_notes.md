# Code Notes

源码版本 `3adf61e154c3fe3fca428ad6bc3818b27a3b8291`

## Implementation

The invocation runs `train.py` with `--n_layer=3`, overriding the config to set `n_layer` to 3. This value is passed to `GPTConfig` and used to instantiate three `Transformer` blocks in the `GPT` model. The model is initialized from scratch, and the training loop uses `CrossEntropyLoss` for optimization.

证据（run.entry@1, run.config@1, run.model@1, run.restores_checkpoint@1, run.forward@1, run.loss@1） [train.py#L1-L40](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L1-L40), [train.py#L74-L80](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L74-L80), [train.py#L212-L218](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L212-L218), [configurator.py#L40-L47](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/configurator.py#L40-L47), [train.py#L138-L165](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L138-L165), [train.py#L41-L73](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L41-L73), [model.py#L100-L130](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L100-L130), [train.py#L220-L257](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L220-L257)

## Methodology

The experiment uses the `ShakespeareCharDataset` for training. The `GPT` model employs causal self-attention, masking future positions to ensure autoregressive generation. The input embedding matrix is shared with the final vocabulary projection. The training loop updates parameters after gradient clipping and scaling.

证据（run.data@1, run.method@1, run.loop@1） [config/train_shakespeare_char.py#L1-L37](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/config/train_shakespeare_char.py#L1-L37), [model.py#L40-L63](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L40-L63), [model.py#L130-L145](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L130-L145), [train.py#L283-L309](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L283-L309)

## 论文方法与目标实现

1. Decoder self-attention masks future positions. · `active`
   论文出处 Attention Is All You Need §3.2.3 (https://arxiv.org/abs/1706.03762); Language Models are Unsupervised Multitask Learners §2.3 (https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
   实现证据（run.method@1） [model.py#L40-L63](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L40-L63)
2. The input embedding matrix is also used for the final vocabulary projection. · `active`
   论文出处 Attention Is All You Need §3.2.3 (https://arxiv.org/abs/1706.03762); Language Models are Unsupervised Multitask Learners §2.3 (https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
   实现证据（run.method@1） [model.py#L130-L145](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L130-L145)

1. The code in model.py:40-63 shows the CausalSelfAttention class. It registers a causal mask (torch.tril) for the non-flash path and uses scaled_dot_product_attention (which is causal by default in this context) for the flash path, ensuring future positions are masked. 2. model.py:138 explicitly ties the weights: self.transformer.wte.weight = self.lm_head.weight, meaning the input embedding matrix is used for the final vocabulary projection.

## 目标行为核对

- Does this invocation load a checkpoint before constructing GPT? **`false`** · run.restores_checkpoint@1 · [train.py#L41-L73](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L41-L73), [train.py#L138-L165](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L138-L165)
