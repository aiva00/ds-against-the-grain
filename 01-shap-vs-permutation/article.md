# I gave a model a useless copy of a feature. SHAP gave it 24% of the credit.

*A controlled test of marginal permutation importance, conditional permutation importance and SHAP when two features are almost the same, and what each method is actually answering.*

*Part 1 of Against the Grain, a weekly series that tests a data science default and offers a sharper alternative.*

Several posts in my LinkedIn feed make the same claim: when features are correlated, popular explanation methods mislead. Permutation importance and SHAP are said to overstate correlated features. I wanted to check that rather than repeat it, so I built a dataset where I know the right answer.

## The test

Six features, 4,000 rows:

- `y = 2*x1 + 1*x2 + noise`
- `x3` is a noisy copy of `x1` (correlation 0.96) with **zero** effect on `y`
- `x4`, `x5`, `x6` are pure noise

In terms of variance explained, the truth is 80% `x1`, 20% `x2`, and 0 for everything else. I trained a random forest (test R² = 0.94) and asked three methods to explain it:

- **Marginal permutation importance (PFI)**: shuffle one column across all rows and measure the loss increase.
- **Conditional permutation importance**: shuffle a column only within bins of the feature it is most correlated with, so unrealistic rows such as (x1 high, x3 low) are not created.
- **SHAP**: mean absolute SHAP value from `TreeExplainer`.

One note on design: I used `max_features=0.5`, so each split sees a random half of the columns and the forest sometimes has to use `x3` in place of `x1`. With the scikit-learn default for regressors (`max_features=1.0`) the forest almost never picks the noisier copy, and my first version of this experiment found nothing at all. That is worth knowing: the "correlated feature problem" only shows up if the model actually uses the copy.

## Share of total importance, by method

| feature | truth | marginal PFI | conditional PFI | SHAP |
|---|---|---|---|---|
| x1 (matters) | 0.80 | 0.62 | 0.26 | 0.44 |
| x2 (matters) | 0.20 | 0.27 | 0.73 | 0.31 |
| **x3 (copy, no effect)** | **0.00** | **0.11** | **0.01** | **0.24** |
| x4, x5, x6 (noise) | 0.00 | 0.00 | 0.00 | 0.00 to 0.01 |

![Importance by method](figures/fig1_importance.png)

Three things stand out.

1. **SHAP gave the useless copy a quarter of the total credit** (0.24), more than twice what marginal PFI did (0.11).
2. **Conditional PFI correctly gave `x3` almost nothing** (0.01), but it also shrank `x1` to 0.26, far below its true 0.80.
3. All three methods correctly ignored the noise columns.

## Why conditional PFI "underestimates" x1

That follows from how the method is defined. Conditional importance asks: *how much does the model lose if I scramble `x1` while keeping what `x3` already tells me about it?* Since `x3` is a near-copy, scrambling `x1` conditionally changes very little. The method measures the *unique* contribution of each feature, so a feature that has a near-twin gets a small score even when it matters a lot.

Marginal PFI and SHAP answer a different question, closer to *how much does the model rely on this column?* Both split credit between `x1` and `x3`, because the forest really does use both. Whether that is "wrong" depends on what you are trying to learn:

- To ask what the model uses, marginal PFI and SHAP are reasonable.
- To ask what drives the outcome, a feature with no effect and 24% of the credit is a misleading answer.
- Conditional PFI is a good tool for spotting features that add nothing beyond another, and a poor one for ranking features that have twins.

## Turning up the correlation

I swept the correlation between `x1` and `x3` and recorded the share of importance given to `x3`, whose true share is always zero:

| corr(x1, x3) | marginal PFI | conditional PFI | SHAP |
|---|---|---|---|
| 0.36 | 0.001 | 0.000 | 0.049 |
| 0.59 | 0.008 | 0.001 | 0.106 |
| 0.80 | 0.033 | 0.004 | 0.161 |
| 0.93 | 0.093 | 0.010 | 0.218 |
| 0.98 | 0.174 | 0.021 | 0.271 |
| 1.00 | 0.248 | 0.030 | 0.300 |

![Correlation sweep](figures/fig2_correlation_sweep.png)

Even at a correlation of 0.36, SHAP gives the useless feature almost 5% of the total. Marginal PFI is near zero there and grows steadily with correlation. Conditional PFI stays below 3.5% throughout. In this setup the claim "correlation inflates importance" holds for marginal PFI and for SHAP, and SHAP is the more affected of the two.

## What did *not* replicate: instability

Another claim I keep seeing is that permutation importance is unstable. I scored the same model 40 times with a single shuffle each:

- On the full 1,600-row test set, the standard deviation of the importance share was tiny (0.003 for `x3`, 0.007 for `x1`).
- On a 150-row evaluation sample, it was about four times larger (0.012 for `x3`; its share ranged from 0.060 to 0.116 across runs).

![Stability](figures/fig3_stability.png)

So the randomness of the shuffle is a real issue when your labelled evaluation set is small, and a non-issue when it is large. Averaging a few repeats fixes most of it. I would not call it a reason to abandon the method.

## Takeaways

- A feature with no effect can receive substantial importance if the model uses a correlated copy of a real driver. In this test, 24% from SHAP and 11% from marginal PFI.
- Conditional PFI avoids that, but measures unique contribution, so it understates features that have near-duplicates. Read it as "what does this add beyond the rest".
- No importance score replaces knowing which question you are asking: what the model uses, or what drives the target.
- Report permutation repeats, especially on small evaluation sets.

This is one synthetic dataset, one seed and one model family, so read the sizes of the gaps as illustrative. The direction held across the whole correlation sweep, but I would repeat it with a gradient-boosted model before leaning on it for your own data.

The notebook is seeded and reproduces every number above: [github.com/aiva00/ds-against-the-grain](https://github.com/aiva00/ds-against-the-grain/tree/main/01-shap-vs-permutation).
