# Code Notes

源码版本 `a543a279456a607f104357b9fb445c2c197f090e`

## Implementation

The script loads California housing data, splits it with a 0.2 test size, and instantiates GradientBoostingRegressor. It configures early stopping with a 0.1 internal validation fraction and the default n_iter_no_change of 10. The model fits on the training split, executing the boosting loop internally before plotting results.

证据（run.entry@1, run.data@1, run.model@1, run.internal_holdout@1, run.config@1） [examples/ensemble/plot_gradient_boosting_early_stopping.py#L1-L28](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L1-L28), [examples/ensemble/plot_gradient_boosting_early_stopping.py#L46-L46](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L46-L46), [examples/ensemble/plot_gradient_boosting_early_stopping.py#L51-L51](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L51-L51), [examples/ensemble/plot_gradient_boosting_early_stopping.py#L47-L47](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L47-L47), [examples/ensemble/plot_gradient_boosting_early_stopping.py#L66-L66](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L66-L66), [examples/ensemble/plot_gradient_boosting_early_stopping.py#L60-L80](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L60-L80), [examples/ensemble/plot_gradient_boosting_early_stopping.py#L68-L100](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L68-L100)

## Methodology

The experiment implements Friedman’s greedy function approximation by fitting additive regression trees stage-wise. Early stopping monitors internal validation performance, halting training after 10 iterations without sufficient improvement. This contrasts with standard boosting, which trains for a fixed number of iterations, allowing comparison of overfitting behavior.

证据（run.method@1, run.forward@1, run.config@1） [sklearn/ensemble/_gb.py#L1743-L1760](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/sklearn/ensemble/_gb.py#L1743-L1760), [examples/ensemble/plot_gradient_boosting_early_stopping.py#L66-L72](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L66-L72), [sklearn/ensemble/_gb.py#L1910-L1920](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/sklearn/ensemble/_gb.py#L1910-L1920), [examples/ensemble/plot_gradient_boosting_early_stopping.py#L67-L67](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L67-L67), [examples/ensemble/plot_gradient_boosting_early_stopping.py#L68-L100](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L68-L100)

## 论文方法与目标实现

1. Gradient boosting fits an additive sequence of regression trees. · `active`
   论文出处 Friedman, Greedy Function Approximation, https://doi.org/10.1214/aos/1013203451
   实现证据（run.method@1） [sklearn/ensemble/_gb.py#L1743-L1760](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/sklearn/ensemble/_gb.py#L1743-L1760)
2. The early-stopping variant holds out internal validation data and stops after insufficient improvement. · `active`
   论文出处 scikit-learn GradientBoostingRegressor early-stopping experiment
   实现证据（run.method@1） [examples/ensemble/plot_gradient_boosting_early_stopping.py#L66-L72](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L66-L72), [sklearn/ensemble/_gb.py#L1910-L1920](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/sklearn/ensemble/_gb.py#L1910-L1920)

1. The docstring for GradientBoostingRegressor explicitly states it builds an additive model in a forward stage-wise fashion where a regression tree is fit in each stage, confirming the method is applied. 2. The script instantiates GradientBoostingRegressor with validation_fraction=0.1 and n_iter_no_change=10. The documentation confirms that setting n_iter_no_change to a number sets aside validation_fraction of the training data as validation and terminates training when the validation score is not improving for that many iterations.

## 目标行为核对

- What fraction of the full dataset is reserved for external model comparison? **`0.2`** · run.external_holdout@1 · [examples/ensemble/plot_gradient_boosting_early_stopping.py#L54-L54](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L54-L54)
- What fraction of the training split is held out inside the early-stop estimator? **`0.1`** · run.internal_holdout@1 · [examples/ensemble/plot_gradient_boosting_early_stopping.py#L60-L80](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L60-L80)
