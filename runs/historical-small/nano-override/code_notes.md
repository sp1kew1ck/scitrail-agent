# Code Notes

源码版本 `3adf61e154c3fe3fca428ad6bc3818b27a3b8291`

## Implementation

The script `train.py` initializes a GPT model and executes a training loop. It uses `get_batch` to load data with shape `[batch_size, block_size]`. The effective batch size is 4, overriding config defaults. The model computes logits and loss via cross-entropy. Checkpoints are saved to `out_dir/ckpt.pt`.

证据（run.entry@1, run.config@1, run.data@1, run.batch@1, run.model@1, run.loss@1, run.output@1） [train.py#L41-L73](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L41-L73), [train.py#L74-L80](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L74-L80), [train.py#L212-L218](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L212-L218), [config/train_shakespeare_char.py#L1-L37](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/config/train_shakespeare_char.py#L1-L37), [train.py#L125-L155](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L125-L155), [train.py#L160-L186](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L160-L186), [train.py#L283-L309](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L283-L309)

## Methodology

The implementation aligns with transformer standards. A causal mask using `torch.tril` ensures decoder self-attention masks future positions. The input embedding matrix weights are tied to the final vocabulary projection. Training starts from scratch without checkpoint restoration. Gradient accumulation and clipping precede optimizer steps.

证据（run.method@1, run.restores_checkpoint@1, run.loop@1） [model.py#L40-L55](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L40-L55), [model.py#L120-L145](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L120-L145), [train.py#L125-L155](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L125-L155), [train.py#L160-L186](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L160-L186), [train.py#L283-L309](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L283-L309)

## 论文方法与目标实现

1. Decoder self-attention masks future positions. · `active`
   论文出处 Attention Is All You Need §3.2.3 (https://arxiv.org/abs/1706.03762); Language Models are Unsupervised Multitask Learners §2.3 (https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
   实现证据（run.method@1） [model.py#L40-L55](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L40-L55)
2. The input embedding matrix is also used for the final vocabulary projection. · `active`
   论文出处 Attention Is All You Need §3.2.3 (https://arxiv.org/abs/1706.03762); Language Models are Unsupervised Multitask Learners §2.3 (https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
   实现证据（run.method@1） [model.py#L120-L145](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L120-L145)

1. The code registers a causal mask buffer using `torch.tril` (lower triangular) when flash attention is not available, which masks future positions in the decoder self-attention. 2. The code explicitly ties the weights of the input embedding matrix (`wte`) to the final vocabulary projection (`lm_head`) via `self.transformer.wte.weight = self.lm_head.weight`.

## 目标行为核对

- Does this invocation load a checkpoint before constructing GPT? **`false`** · run.restores_checkpoint@1 · [train.py#L125-L155](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L125-L155), [train.py#L160-L186](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L160-L186)
