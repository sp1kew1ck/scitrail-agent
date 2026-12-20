# Overview

源码版本 `bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144`

## Purpose

This run traces the invocation of src/train.py with experiment=example to determine the actual path for model.optimizer.lr. The focus is on resolving the numeric value 0.002 from the configuration hierarchy, ensuring the training logic correctly loads and applies the specified learning rate for the MNISTDataModule.

证据（run.entry@1, run.config@1, run.data_module@1） [src/train.py#L39-L45](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/src/train.py#L39-L45), [configs/experiment/example.yaml#L1-L40](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/configs/experiment/example.yaml#L1-L40), [src/train.py#L105-L111](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/src/train.py#L105-L111), [src/train.py#L128-L132](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/src/train.py#L128-L132), [configs/data/mnist.yaml#L1-L1](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/configs/data/mnist.yaml#L1-L1), [src/train.py#L58-L58](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/src/train.py#L58-L58)

## Structure

The repository separates training logic in src/ from Hydra YAML configurations in configs/. The entry point src/train.py orchestrates the process, loading data, model, and trainer settings. This modular structure allows the experiment=example override to dynamically configure the model optimizer, specifically targeting the learning rate parameter within the defined hierarchy.

证据（run.structure@1, run.entry@1） [src/train.py#L39-L45](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/src/train.py#L39-L45), [configs/train.yaml#L1-L40](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/configs/train.yaml#L1-L40), [configs/model/mnist.yaml#L1-L25](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/configs/model/mnist.yaml#L1-L25), [configs/experiment/example.yaml#L1-L40](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/configs/experiment/example.yaml#L1-L40), [src/train.py#L105-L111](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/src/train.py#L105-L111), [src/train.py#L128-L132](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/src/train.py#L128-L132)

## Experiment

The experiment executes src/train.py with the example configuration. The accepted fact confirms that model.optimizer.lr resolves to 0.002. This value is loaded from the Hydra configuration and passed to the optimizer during construction. The trace validates that the specific numeric focus is correctly applied within the training pipeline for the MNISTDataModule.

证据（run.entry@1, run.config@1, run.data_module@1） [src/train.py#L39-L45](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/src/train.py#L39-L45), [configs/experiment/example.yaml#L1-L40](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/configs/experiment/example.yaml#L1-L40), [src/train.py#L105-L111](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/src/train.py#L105-L111), [src/train.py#L128-L132](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/src/train.py#L128-L132), [configs/data/mnist.yaml#L1-L1](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/configs/data/mnist.yaml#L1-L1), [src/train.py#L58-L58](https://github.com/ashleve/lightning-hydra-template/blob/bddbc24b82ab6ccfa6243e815a49dc5bfe8d4144/src/train.py#L58-L58)

