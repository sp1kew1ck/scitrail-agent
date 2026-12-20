# Runbook

源码版本 `bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144`

## Setup

Execute the training script using the provided command: `python src/train.py experiment=example`. This invocation targets the `src/train.py` entry point. The controller verifies the setup statically, confirming the file exists and the Hydra configuration structure is valid for the specified experiment.

证据（run.entry@1, run.launch@1） [src/train.py#L39-L45](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/src/train.py#L39-L45), [configs/experiment/example.yaml#L1-L40](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/configs/experiment/example.yaml#L1-L40), [src/train.py#L105-L111](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/src/train.py#L105-L111), [src/train.py#L128-L132](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/src/train.py#L128-L132), [src/train.py#L39-L74](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/src/train.py#L39-L74), [configs/train.yaml#L1-L40](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/configs/train.yaml#L1-L40)

## Configuration

The command sets `experiment=example`, which overrides the default learning rate. While the base MNIST config defaults `model.optimizer.lr` to 0.001, the example experiment configuration explicitly sets this value to 0.002. This override is the active configuration fact for the run.

证据（run.config@1, run.defaults@1） [configs/experiment/example.yaml#L1-L40](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/configs/experiment/example.yaml#L1-L40), [configs/model/mnist.yaml#L1-L25](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/configs/model/mnist.yaml#L1-L25)

## Outputs

Results are directed to the Hydra output directory. The configuration specifies `task_name: 'train'` and the command line provides `experiment: 'example'`. Hydra uses these parameters to construct the unique run directory path where logs and artifacts are stored.

证据（run.output@1） [configs/train.yaml#L1-L40](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/configs/train.yaml#L1-L40)

- 工作目录 `.` · 验证级别 `static`
  argv ["python", "src/train.py", "experiment=example"]


## 目标行为核对

- Which concrete data module is instantiated? Give its class name. **`"MNISTDataModule"`** · run.data_module@1 · [configs/data/mnist.yaml#L1-L1](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/configs/data/mnist.yaml#L1-L1), [src/train.py#L58-L58](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/src/train.py#L58-L58)
