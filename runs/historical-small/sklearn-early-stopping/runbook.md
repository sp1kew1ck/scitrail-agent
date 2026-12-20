# Runbook

源码版本 `a543a279456a607f104357b9fb445c2c197f090e`

## Setup

Execute the script using `python examples/ensemble/plot_gradient_boosting_early_stopping.py` from the repository root. The environment requires Python with scikit-learn and matplotlib installed. Static analysis confirms the necessary imports are present, but runtime execution success is not verified by the provided observations.

证据（run.entry@1, run.launch@1） [examples/ensemble/plot_gradient_boosting_early_stopping.py#L1-L28](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L1-L28), [examples/ensemble/plot_gradient_boosting_early_stopping.py#L42-L49](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L42-L49)

## Configuration

The script loads the California Housing dataset and splits it with a 0.2 external test size. The Gradient Boosting model is configured with an internal validation fraction of 0.1. The `n_iter_no_change` parameter is set to the default value of 10, as no override is applied in the visible code.

证据（run.data@1, run.external_holdout@1, run.internal_holdout@1, run.config@1） [examples/ensemble/plot_gradient_boosting_early_stopping.py#L46-L46](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L46-L46), [examples/ensemble/plot_gradient_boosting_early_stopping.py#L51-L51](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L51-L51), [examples/ensemble/plot_gradient_boosting_early_stopping.py#L54-L54](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L54-L54), [examples/ensemble/plot_gradient_boosting_early_stopping.py#L60-L80](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L60-L80), [examples/ensemble/plot_gradient_boosting_early_stopping.py#L68-L100](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L68-L100)

## Outputs

The script generates a matplotlib plot comparing model performance. The specific file path or display behavior is not explicitly defined in the provided facts, only that `matplotlib.pyplot` is imported and used for plotting. No other output artifacts are documented in the active evidence.

证据（run.output@1） [examples/ensemble/plot_gradient_boosting_early_stopping.py#L44-L44](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L44-L44), [examples/ensemble/plot_gradient_boosting_early_stopping.py#L59-L62](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L59-L62)

- 工作目录 `.` · 验证级别 `static`
  argv ["python", "examples/ensemble/plot_gradient_boosting_early_stopping.py"]


## 目标行为核对

- What fraction of the full dataset is reserved for external model comparison? **`0.2`** · run.external_holdout@1 · [examples/ensemble/plot_gradient_boosting_early_stopping.py#L54-L54](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L54-L54)
- What fraction of the training split is held out inside the early-stop estimator? **`0.1`** · run.internal_holdout@1 · [examples/ensemble/plot_gradient_boosting_early_stopping.py#L60-L80](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L60-L80)
