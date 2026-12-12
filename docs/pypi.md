# TabSil

TabSil is a tabular foundation model. One model handles both classification and regression: give it a training table and it predicts test rows in a single forward pass (in-context learning), with no gradient steps on your data. It is trained only on synthetic tables drawn from a structural causal model prior.

*Sil* (실) is Korean for *thread*: the model reads a table by weaving through its columns and rows.

This package is inference only: the model, the scikit-learn style estimators and loading the weights from the Hugging Face Hub ([aiden-jeon/tabsil-1-5](https://huggingface.co/aiden-jeon/tabsil-1-5)). Training, the synthetic-data prior and the benchmarks are in the [GitHub repository](https://github.com/Aiden-Jeon/tabsil).

## Install

```bash
uv add tabsil                     # or: pip install tabsil
```

Python ≥ 3.11, PyTorch ≥ 2.11.

## Use

Without a model, the estimators download the 1.5 weights from the Hub repo `aiden-jeon/tabsil-1-5` at the tag `v1.5` (`tabsil.recipe.HUB_REPO` and `HUB_REVISION`), so a release keeps the same weights when the repo's `main` changes:

```python
from tabsil import TabSilClassifier, TabSilRegressor

clf = TabSilClassifier(device="cuda").fit(X_train, y_train)
proba = clf.predict_proba(X_test)

reg = TabSilRegressor(device="cuda").fit(X_train, y_train)
y_pred = reg.predict(X_test)
```

Since tabsil 0.1.2 the same weights also run zero-shot forecasting (`TabSilForecaster`), outlier detection and imputation (`TabSilUnsupervised`) and treatment effects (`TabSilCATE`). For forecasting the v1.2 weights score higher on fev-bench, so from tabsil 0.2.3 `TabSilForecaster()` downloads those. From tabsil 0.2.3, a table with more than 50,000 (regression) or 200,000 (classification) training rows gives each ensemble member its own subset of that many rows (`max_context_rows=None` turns it off), and `text_features="tfidf"` turns free-text columns into TF-IDF features (off by default). From tabsil 0.2.4, a classification member reads 50,000 rows on tables above 200,000 training rows, the members' preprocessing runs in threads, and tables of up to 10,000,000 training rows are supported. From tabsil 0.2.5, `TabSilUnsupervised.outlier_score` is a kNN distance in TabSil's row representation, higher on ADBench than the chain-rule density, which stays available as `method="density"`, and a sampled fit on a numeric float32 array casts only each member's rows to float64 (on a 10M × 500 table the host memory peak falls from about 144 GB to 25–31 GB, with the same predictions). Other weights, the inference settings and these estimators are described in the [repository README](https://github.com/Aiden-Jeon/tabsil#use).

## Results

On [TabArena](https://huggingface.co/spaces/TabArena/leaderboard) (every split of the 51 datasets, the leaderboard's default view), TabArena's maintainers ran the 1.5 weights with the leaderboard's protocol: 1893 Elo, 6th of the 115 models of their run, against 1724 (17th) for the v1 entry `TabSil`, which stays on the leaderboard next to it ([autogluon/tabarena#770](https://github.com/autogluon/tabarena/pull/770), merged 2026-12-07; on that date the public leaderboard did not list the entry yet). On TabArena-Lite the same run gives 1921. The repository's harness, which compares weights without the leaderboard's bagging, gives 1874 (v1.2: 1827, v1: 1759). The charts, the other benchmarks and how they were run are in the [repository README](https://github.com/Aiden-Jeon/tabsil#benchmarks) and on the [model card](https://huggingface.co/aiden-jeon/tabsil-1-5).

## License

Apache License 2.0. See `LICENSE` and `NOTICE`.
