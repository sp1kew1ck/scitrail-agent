# Code Notes

源码版本 `acc295dc7b90714f1bf47f06004fc19a7fe235c4`

## Implementation

The invocation `python main.py --model GRU --dry-run` initializes an `RNNModel` with a GRU core. The forward pass executes `Embedding -> GRU -> Linear`. The training loop processes one batch via `get_batch`, computes loss using `criterion`, and immediately breaks due to the dry-run flag, preventing parameter updates.

证据（run.entry@1, run.model@1, run.forward@1, run.loop@1） [main.py#L35-L66](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L35-L66), [main.py#L51-L57](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L51-L57), [model.py#L1-L32](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/model.py#L1-L32), [main.py#L107-L110](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L107-L110), [main.py#L163-L198](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L163-L198), [main.py#L207-L208](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L207-L208)

## Methodology

The experiment validates the GRU architecture path, not the Transformer. Consequently, the causal self-attention mask and tied output projection weights described in the paper are inactive. The dry-run mode restricts execution to a single forward pass and loss calculation, outputting logs to stdout without writing checkpoints or updating weights.

证据（run.method@1, run.output@1, run.loss@1） [main.py#L1-L34](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L1-L34), [main.py#L35-L66](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L35-L66), [main.py#L201-L204](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L201-L204), [main.py#L163-L198](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L163-L198)

## 论文方法与目标实现

1. A causal self-attention mask prevents attention to future tokens. · `inactive`
   论文出处 Attention Is All You Need §3.2.3 and §3.4 (https://arxiv.org/abs/1706.03762)
   实现证据（run.method@1） [main.py#L1-L34](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L1-L34), [main.py#L35-L66](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L35-L66)
2. The token embedding also supplies the final output projection weights. · `inactive`
   论文出处 Attention Is All You Need §3.2.3 and §3.4 (https://arxiv.org/abs/1706.03762)
   实现证据（run.method@1） [main.py#L1-L34](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L1-L34), [main.py#L35-L66](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L35-L66)

1. argv selects --model GRU, which maps to RNNModel in main.py, not TransformerModel. The causal self-attention mask is a Transformer-specific component (Attention Is All You Need §3.2.3/§3.4) and is not instantiated or executed when the GRU model is selected. 2. The statement refers to tying token embedding and output projection weights in the Transformer architecture. Since --model GRU is selected, the TransformerModel is not instantiated. Additionally, the --tied flag is not present in argv, so weight tying is not enabled for the selected RNNModel either.

## 目标行为核对

- Does the selected parameter update use AdamW? **`false`** · run.uses_adamw@1 · [main.py#L1-L34](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L1-L34)
