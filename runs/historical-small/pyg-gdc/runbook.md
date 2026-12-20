# Runbook

源码版本 `767ddba738b9203640c7b94279afaf7cfe210e1e`

## Setup

Execute the GCN example script from the repository root. The command `python examples/gcn.py --use_gdc` launches the training pipeline. This static invocation verifies the script exists and the argument is defined in the argparse configuration.

证据（run.entry@1, run.launch@1） [examples/gcn.py#L1-L28](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L1-L28), [examples/gcn.py#L18-L24](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L18-L24), [examples/gcn.py#L84-L90](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L84-L90), [examples/gcn.py#L1-L40](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L1-L40)

## Configuration

The `--use_gdc` flag is a boolean argument. When provided, it sets the effective configuration value to true. This overrides the default false state. The configuration directly influences the model construction parameters, specifically disabling internal normalization within the graph convolution layers.

证据（run.config@1, run.defaults@1, run.layer_normalizes@1） [examples/gcn.py#L1-L28](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L1-L28), [examples/gcn.py#L41-L80](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L41-L80)

## Outputs

The pipeline processes the Planetoid dataset. Results are logged to Weights & Biases (wandb) using the `init_wandb` and `log` functions. The specific metric values or final accuracy scores are not present in the provided evidence, so only the logging destination is confirmed.

证据（run.data@1, run.output@1） [examples/gcn.py#L34-L34](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L34-L34), [examples/gcn.py#L1-L40](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L1-L40)

- 工作目录 `.` · 验证级别 `static`
  argv ["python", "examples/gcn.py", "--use_gdc"]


## 目标行为核对

- Do the actual constructed convolution layers enable internal normalization? **`false`** · run.layer_normalizes@1 · [examples/gcn.py#L41-L80](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L41-L80)
