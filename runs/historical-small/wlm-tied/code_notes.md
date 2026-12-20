# Code Notes

源码版本 `acc295dc7b90714f1bf47f06004fc19a7fe235c4`

## Implementation

The entry point `main.py` parses arguments including `--tied` and `--dry-run`. It instantiates `RNNModel` (LSTM) rather than a Transformer. The forward pass applies embedding, dropout, RNN, and decoder layers. The `--tied` flag ties encoder and decoder weights during initialization, but the forward computation remains a standard RNN pipeline without attention masks.

证据（run.entry@1, run.model@1, run.forward@1） [main.py#L1-L34](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L1-L34), [main.py#L51-L57](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L51-L57), [model.py#L1-L32](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/model.py#L1-L32), [main.py#L107-L110](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L107-L110), [model.py#L32-L66](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/model.py#L32-L66)

## Methodology

The experiment uses `nn.CrossEntropyLoss` for training. The `--dry-run` flag causes the training loop to break after the first batch, preventing full convergence. Output metrics are printed to stdout. The provided evidence does not confirm the use of causal self-attention or specific optimizer details like AdamW, leaving these aspects unverified.

证据（run.loss@1, run.loop@1, run.output@1, run.uses_adamw@1） [main.py#L128-L165](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L128-L165), [main.py#L207-L208](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L207-L208), [main.py#L201-L204](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L201-L204), [main.py#L230-L231](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L230-L231), [main.py#L1-L34](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L1-L34)

## 论文方法与目标实现

1. A causal self-attention mask prevents attention to future tokens. · `unresolved`
   论文出处 Attention Is All You Need §3.2.3 and §3.4 (https://arxiv.org/abs/1706.03762)
2. The token embedding also supplies the final output projection weights. · `unresolved`
   论文出处 Attention Is All You Need §3.2.3 and §3.4 (https://arxiv.org/abs/1706.03762)

## 目标行为核对

- Does the selected parameter update use AdamW? **`false`** · run.uses_adamw@1 · [main.py#L1-L34](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L1-L34)
