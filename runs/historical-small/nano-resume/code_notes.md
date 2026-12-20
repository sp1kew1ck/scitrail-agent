# Code Notes

源码版本 `3adf61e154c3fe3fca428ad6bc3818b27a3b8291`

## Implementation

The entry point `train.py` loads configuration via `configurator.py`, overriding `n_layer` to 2 from the CLI. However, the `resume` branch forces model arguments from the checkpoint, setting `n_layer` to 4. The GPT model is constructed with these checkpoint-derived parameters, ignoring the CLI override for architecture dimensions.

证据（run.entry@1, run.config@1, run.model@1, run.forward@1, run.restores_checkpoint@1） [train.py#L1-L40](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L1-L40), [train.py#L74-L80](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L74-L80), [train.py#L212-L218](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L212-L218), [configurator.py#L40-L47](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/configurator.py#L40-L47), [train.py#L147-L172](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L147-L172), e1

## Methodology

The GPT implementation uses a causal mask (`torch.tril`) to prevent attending to future positions, aligning with standard decoder self-attention. It also ties the input embedding matrix to the final vocabulary projection. The training loop updates parameters via `optimizer.step` after gradient accumulation, though the specific loss function definition is not visible in the provided excerpts.

证据（run.method@1, run.loop@1, run.loss@1） [model.py#L40-L55](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L40-L55), [model.py#L130-L145](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L130-L145), [train.py#L311-L311](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L311-L311), [train.py#L115-L131](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L115-L131), [train.py#L147-L172](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L147-L172)

## 论文方法与目标实现

1. Decoder self-attention masks future positions. · `active`
   论文出处 Attention Is All You Need §3.2.3 (https://arxiv.org/abs/1706.03762); Language Models are Unsupervised Multitask Learners §2.3 (https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
   实现证据（run.method@1） [model.py#L40-L55](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L40-L55)
2. The input embedding matrix is also used for the final vocabulary projection. · `active`
   论文出处 Attention Is All You Need §3.2.3 (https://arxiv.org/abs/1706.03762); Language Models are Unsupervised Multitask Learners §2.3 (https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
   实现证据（run.method@1） [model.py#L130-L145](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L130-L145)

1. The GPT model registers a causal mask buffer (torch.tril) in the Transformer class (model.py:49) and uses it in the forward pass to mask future positions, consistent with the statement. 2. The GPT model explicitly ties the input embedding weight to the output projection weight (self.transformer.wte.weight = self.lm_head.weight) in model.py:138, confirming the shared matrix.

## 目标行为核对

- Does this invocation load a checkpoint before constructing GPT? **`true`** · run.restores_checkpoint@1 · [train.py#L147-L172](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L147-L172)
