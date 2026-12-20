# Runbook

源码版本 `acc295dc7b90714f1bf47f06004fc19a7fe235c4`

## Setup

Execute the entry point `main.py` from the current directory. The invocation includes flags `--tied`, `--emsize 64`, `--nhid 64`, and `--dry-run`. This static launch verifies argument definitions without executing the full training loop, ensuring the command structure matches the argparse configuration in the source.

证据（run.entry@1, run.launch@1） [main.py#L1-L34](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L1-L34), [main.py#L51-L57](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L51-L57), [main.py#L13-L34](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L13-L34)

## Configuration

The `--tied` flag is a boolean parameter controlling weight tying. The `--emsize` and `--nhid` arguments set embedding and hidden layer dimensions to 64. The `--dry-run` flag triggers an early exit path. Note: Optimizer type (e.g., AdamW) is not evidenced in the provided excerpts, leaving the specific optimization method unresolved.

证据（run.entry@1） [main.py#L1-L34](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L1-L34), [main.py#L51-L57](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L51-L57)

## Outputs

The script writes training metrics, including loss and perplexity, to standard output via `print()` statements. In the `--dry-run` mode, execution breaks before any file-based checkpointing or result saving occurs. No persistent artifacts are generated; all observable data is streamed to the console during the brief execution window.

证据（run.output@1） [main.py#L201-L204](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L201-L204), [main.py#L230-L231](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L230-L231)

- 工作目录 `.` · 验证级别 `static`
  argv ["python", "main.py", "--tied", "--emsize", "64", "--nhid", "64", "--dry-run"]


## 目标行为核对

- Does the selected parameter update use AdamW? **`false`** · run.uses_adamw@1 · [main.py#L1-L34](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/main.py#L1-L34)
