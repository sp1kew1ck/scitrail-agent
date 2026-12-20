# Runbook

源码版本 `4174d08e42fb04453a373a1208bb086913347adf`

## Setup

Execute the classification training script from the repository root. The command targets the CPU device and loads a specific fixture checkpoint. It initializes the ResNet18 model architecture and prepares the environment for evaluation without training updates.

证据（run.entry@1） [references/classification/train.py#L524-L528](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/references/classification/train.py#L524-L528), [references/classification/train.py#L523-L528](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/references/classification/train.py#L523-L528)

## Configuration

The invocation sets the test-only mode to true, disabling optimizer restoration. It enables model EMA evaluation and specifies the fixture data path. The configuration ensures the system loads the checkpoint metadata and prepares the validation dataset for inference.

证据（run.config@1, run.data@1） [references/classification/train.py#L464-L477](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/references/classification/train.py#L464-L477), [references/classification/train.py#L146-L178](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/references/classification/train.py#L146-L178)

## Outputs

Results are logged directly to standard output. No checkpoint files are written during this test-only execution. The system evaluates the EMA model and reports metrics, while the loss calculation remains ambiguous due to branch conditions in the evaluation path.

证据（run.output@1, run.evaluates_ema@1） [references/classification/train.py#L358-L360](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/references/classification/train.py#L358-L360), [references/classification/train.py#L357-L358](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/references/classification/train.py#L357-L358)

- 工作目录 `.` · 验证级别 `static`
  argv ["python", "references/classification/train.py", "--model", "resnet18", "--resume", "fixture.pt", "--test-only", "--model-ema", "--device", "cpu", "--data-path", "fixture-data"]


## 目标行为核对

- Does the selected resume path restore optimizer state? **`false`** · run.restores_optimizer@1 · [references/classification/train.py#L344-L345](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/references/classification/train.py#L344-L345)
- Does test-only evaluation use the EMA model? **`true`** · run.evaluates_ema@1 · [references/classification/train.py#L357-L358](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/references/classification/train.py#L357-L358)
