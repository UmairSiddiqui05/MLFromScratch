# MLFromScratch: Machine Learning Notebooks

Jupyter notebooks working through the core of machine learning and data science, from NumPy and pandas basics to neural networks written from scratch and compact PyTorch models. Most models are implemented by hand before reaching for a library.

| # | Notebook | Highlights |
|---|---|---|
| 01 | [NumPy & pandas foundations](01-numpy-pandas-foundations) | Array operations, broadcasting, indexing, DataFrame cleaning, grouping and aggregation on a student performance dataset |
| 02 | [Naive Bayes spam classifier](02-naive-bayes-spam-classifier) | Multinomial Naive Bayes **from scratch** on the SMS Spam Collection: tokenization, stop words, Laplace smoothing, log-probabilities, precision/recall |
| 03 | [Data visualization & KDE](03-data-visualization-and-kde) | Matching plot types to data types, common charts in matplotlib, and a Gaussian kernel density estimator implemented by hand |
| 04 | [Logistic regression spam detection](04-logistic-regression-spam) | Logistic regression **from scratch**: bag-of-words features, sigmoid, cross-entropy, gradient descent, regularization and evaluation |
| 05 | [Regression, classification & clustering](05-regression-classification-clustering) | OLS by the normal equation, batch gradient descent with learning-rate analysis, feature scaling, classifiers with cross-validation, and clustering (California Housing and more) |
| 06 | [Neural networks, CNNs & RNNs](06-neural-networks-cnns-rnns) | An MLP **in NumPy only** (forward pass, backprop, cross-entropy, SGD) on Forest Cover Type with a logistic baseline, then CNNs and RNNs |
| 07 | [Image & text classifiers](07-image-and-text-classifiers) | Under a 1M-parameter cap: a ResNet-9-style CNN (686K params, **86.3%** held-out accuracy on 10-class 32×32 images) and a text sentiment model (745K params, **88.1%** on reviews). Uses label smoothing, AdamW, OneCycleLR, with trained weights included |
| 08 | [Python data exercises](08-python-data-exercises) | Ten short exercise sets: Python data structures, functions and lambdas, NumPy, pandas Series and DataFrames, missing data, file I/O, multi-indexing and groupby, regression set-up, matplotlib, and PyTorch tensors |

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install numpy pandas matplotlib seaborn scikit-learn torch jupyter
jupyter notebook
```

Small datasets are included next to the notebooks that use them. The large image and text pools for notebook 07 aren't included, but the saved weights and `results.json` are.
