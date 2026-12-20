# Runbook

源码版本 `acc295dc7b90714f1bf47f06004fc19a7fe235c4`

## Setup

Execute the entry point `main.py` using Python. The invocation specifies the model type as `Transformer` and the output path as `model-transformer.pt`. This setup overrides the default `LSTM` configuration defined in the script's argument parser.

证据（run.entry@1, run.config@1, run.output@1） [main.py#L1-L28](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L1-L28), [main.py#L51-L57](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L51-L57), [main.py#L198-L230](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L198-L230), [main.py#L270-L290](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L270-L290)

## Configuration

The `--model` argument is set to `Transformer`, overriding the default `LSTM`. The `--save` argument directs output to `model-transformer.pt`. The script uses NLLLoss for evaluation. The optimizer is not explicitly defined in the provided evidence, so its specific type remains unknown.

证据（run.config@1, run.output@1, run.uses_adamw@1） [main.py#L1-L28](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L1-L28), [main.py#L198-L230](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L198-L230), [main.py#L270-L290](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L270-L290), [main.py#L109-L109](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L109-L109)

## Outputs

The process writes the trained model to `model-transformer.pt`. This path is explicitly provided via the `--save` argument. The code structure implies standard PyTorch saving behavior, but the exact serialization format or additional artifacts are not detailed in the current observations.

证据（run.output@1） [main.py#L198-L230](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L198-L230), [main.py#L270-L290](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L270-L290)

- 工作目录 `.` · 验证级别 `static`
  argv ["python", "main.py", "--model", "Transformer", "--save", "model-transformer.pt"]


## 目标行为核对

- Does the selected parameter update use AdamW? **`false`** · run.uses_adamw@1 · [main.py#L109-L109](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L109-L109)
