# Code Notes

源码版本 `767ddba738b9203640c7b94279afaf7cfe210e1e`

## Implementation

The script `examples/gcn.py` initializes a GCN model with `normalize=False` due to the `--use_gdc` flag. It loads Planetoid data and passes `x`, `edge_index`, and `edge_weight` to the forward pass. The model applies dropout and two GCNConv layers. Training uses an optimizer step after backward propagation, with results logged to Weights & Biases.

证据（run.entry@1, run.config@1, run.data@1, run.batch@1, run.model@1, run.forward@1, run.loop@1, run.output@1） [examples/gcn.py#L1-L28](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L1-L28), [examples/gcn.py#L18-L24](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L18-L24), [examples/gcn.py#L84-L90](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L84-L90), [examples/gcn.py#L34-L34](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L34-L34), [examples/gcn.py#L57-L57](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L57-L57), [examples/gcn.py#L80-L80](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L80-L80), [examples/gcn.py#L49-L49](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L49-L49), [examples/gcn.py#L65-L65](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L65-L65), [examples/gcn.py#L65-L68](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L65-L68), [examples/gcn.py#L57-L62](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L57-L62), [examples/gcn.py#L41-L80](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L41-L80), [examples/gcn.py#L1-L40](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L1-L40)

## Methodology

The experiment evaluates graph convolution aggregation. The paper states layers compute symmetric degree normalization, but the `--use_gdc` flag disables this internal normalization (`normalize=False`). This shifts the responsibility for normalization to the GDC preprocessing step, altering the message aggregation mechanism compared to the standard GCN implementation described in the source.

证据（run.method@1, run.layer_normalizes@1） [examples/gcn.py#L49-L60](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L49-L60), [torch_geometric/nn/conv/gcn_conv.py#L55-L70](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/torch_geometric/nn/conv/gcn_conv.py#L55-L70), [examples/gcn.py#L52-L55](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L52-L55), [examples/gcn.py#L41-L80](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L41-L80)

## 论文方法与目标实现

1. A graph convolution aggregates neighbor messages. · `active`
   论文出处 Semi-Supervised Classification with Graph Convolutional Networks §2 (https://arxiv.org/abs/1609.02907)
   实现证据（run.method@1） [examples/gcn.py#L49-L60](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L49-L60), [torch_geometric/nn/conv/gcn_conv.py#L55-L70](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/torch_geometric/nn/conv/gcn_conv.py#L55-L70)
2. The layer computes symmetric degree normalization on the adjacency. · `inactive`
   论文出处 Semi-Supervised Classification with Graph Convolutional Networks §2 (https://arxiv.org/abs/1609.02907)
   实现证据（run.method@1） [examples/gcn.py#L52-L55](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L52-L55), [torch_geometric/nn/conv/gcn_conv.py#L55-L70](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/torch_geometric/nn/conv/gcn_conv.py#L55-L70)

1. The model uses GCNConv which aggregates neighbor messages via matrix multiplication with the adjacency matrix. 2. With --use_gdc, normalize is set to False in GCNConv, disabling the symmetric degree normalization inside the layer.

## 目标行为核对

- Do the actual constructed convolution layers enable internal normalization? **`false`** · run.layer_normalizes@1 · [examples/gcn.py#L41-L80](https://github.com/pyg-team/pytorch_geometric/blob/767ddba738b9203640c7b94279afaf7cfe210e1e/examples/gcn.py#L41-L80)
