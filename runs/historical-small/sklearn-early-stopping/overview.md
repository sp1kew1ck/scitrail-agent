# Overview

源码版本 `a543a279456a607f104357b9fb445c2c197f090e`

## Purpose

Demonstrate early stopping in GradientBoostingRegressor by monitoring validation loss. The script visualizes how n_iter_no_change controls training termination, using the California housing dataset to illustrate convergence behavior and model selection.

证据（run.entry@1, run.model@1, run.data@1） [examples/ensemble/plot_gradient_boosting_early_stopping.py#L1-L28](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L1-L28), [examples/ensemble/plot_gradient_boosting_early_stopping.py#L47-L47](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L47-L47), [examples/ensemble/plot_gradient_boosting_early_stopping.py#L66-L66](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L66-L66), [examples/ensemble/plot_gradient_boosting_early_stopping.py#L46-L46](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L46-L46), [examples/ensemble/plot_gradient_boosting_early_stopping.py#L51-L51](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L51-L51)

## Structure

The entry point loads data, splits it into training and external holdout sets, and configures the regressor. It iteratively fits the model, tracking internal validation scores to trigger early stopping based on the specified integer parameter.

证据（run.entry@1, run.config@1, run.external_holdout@1, run.internal_holdout@1） [examples/ensemble/plot_gradient_boosting_early_stopping.py#L1-L28](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L1-L28), [examples/ensemble/plot_gradient_boosting_early_stopping.py#L68-L100](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L68-L100), [examples/ensemble/plot_gradient_boosting_early_stopping.py#L54-L54](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L54-L54), [examples/ensemble/plot_gradient_boosting_early_stopping.py#L60-L80](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L60-L80)

## Experiment

The experiment executes the supplied script to trace the early-stopping mechanism. It references the accepted entry fact to confirm the execution path, verifying that the integer configuration value governs the stopping criterion during the gradient boosting process.

证据（run.entry@1, run.config@1） [examples/ensemble/plot_gradient_boosting_early_stopping.py#L1-L28](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L1-L28), [examples/ensemble/plot_gradient_boosting_early_stopping.py#L68-L100](https://github.com/scikit-learn/scikit-learn/blob/a543a279456a607f104357b9fb445c2c197f090e/examples/ensemble/plot_gradient_boosting_early_stopping.py#L68-L100)

