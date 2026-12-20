# Code Notes

源码版本 `4174d08e42fb04453a373a1208bb086913347adf`

## Implementation

The entry point parses arguments and invokes main. With --test-only, the training loop is skipped. The script loads a checkpoint, restoring the EMA model state. It constructs an ImageFolder dataset for validation. The evaluate function runs on the EMA model, logging results to stdout without saving files.

证据（run.entry@1, run.config@1, run.data@1, run.loop@1, run.output@1） [references/classification/train.py#L524-L528](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/references/classification/train.py#L524-L528), [references/classification/train.py#L523-L528](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/references/classification/train.py#L523-L528), [references/classification/train.py#L464-L477](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/references/classification/train.py#L464-L477), [references/classification/train.py#L146-L178](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/references/classification/train.py#L146-L178), [references/classification/train.py#L353-L360](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/references/classification/train.py#L353-L360), [references/classification/train.py#L358-L360](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/references/classification/train.py#L358-L360)

## Methodology

The experiment evaluates ResNet18 using exponential moving average weights, consistent with Mean Teacher. No training updates occur; the optimizer is not restored. The paper's claim of pre-evaluation training is inactive here. The loss computation path remains ambiguous due to branch conditions in the evaluation logic.

证据（run.model@1, run.evaluates_ema@1, run.restores_optimizer@1, run.method@1） [references/classification/train.py#L244-L278](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/references/classification/train.py#L244-L278), [references/classification/train.py#L357-L358](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/references/classification/train.py#L357-L358), [references/classification/train.py#L344-L345](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/references/classification/train.py#L344-L345), e1, [references/classification/train.py#L330-L354](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/references/classification/train.py#L330-L354)

## 论文方法与目标实现

1. Exponential moving average weights are used as the model evaluated by this experiment. · `active`
   论文出处 Averaged weights in Mean Teacher, https://arxiv.org/abs/1703.01780
   实现证据（run.method@1） e1, [references/classification/train.py#L330-L354](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/references/classification/train.py#L330-L354)
2. The run performs training updates before evaluation. · `inactive`
   论文出处 TorchVision training reference experiment contract
   实现证据（run.method@1） [references/classification/train.py#L330-L354](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/references/classification/train.py#L330-L354)

1. The invocation includes --model-ema, and the checkpoint fixture contains a 'model_ema' key. In the resume block (e24), since args.test_only is true, the code loads the model_ema state dict (line 349). The test-only path subsequently evaluates using this EMA model. 2. The invocation includes --test-only. In the resume block (e24), the condition 'if not args.test_only' (line 344) prevents loading the optimizer and lr_scheduler. The test-only branch (line 353) proceeds directly to evaluation, skipping the training loop where updates (e25) would occur.

## 目标行为核对

- Does the selected resume path restore optimizer state? **`false`** · run.restores_optimizer@1 · [references/classification/train.py#L344-L345](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/references/classification/train.py#L344-L345)
- Does test-only evaluation use the EMA model? **`true`** · run.evaluates_ema@1 · [references/classification/train.py#L357-L358](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/references/classification/train.py#L357-L358)
