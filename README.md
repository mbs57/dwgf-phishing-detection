# DWGF phishing detection: experiment code, results and manuscript

Code, outputs and manuscript for the paper:

> **An Adaptive Framework Integrating Gradient Optimized Ensemble Model and Hybrid Feature Selection for Real-Time Phishing Detection with Explainable Predictions**
> M. B. Shuvo, S. I. Neela, A. Talukder, P. P. Roy, M. D. Hossain, M. A. Ali and T. Sultana (manuscript under review)

The deployed Streamlit application and its code live in a separate repository: [mbs57/Phishing](https://github.com/mbs57/Phishing) ([live app](https://phishing-app.streamlit.app/)).

## What is in the paper

- **DWGF (Dynamic Weighted Gradient Fusion):** a constrained, regularized log-loss mixture of random forest, XGBoost and LightGBM probabilities, solved with SLSQP and an analytic gradient, with a calibration-selected decision threshold.
- **BER-style hybrid feature selection:** a two-of-three vote of a shadow-feature test, ElasticNet and RFECV under grouped cross-validation.
- **Grouped evaluation:** rows with identical feature vectors are kept in the same partition on the UCI, Tan and Vrbančič full benchmarks; comparisons use paired tests with Holm correction.
- **External validation:** the recorded feature vectors of 1,000 contemporary URLs (D4_V) scored by a deployment-aligned DWGF after a label-free feature alignment, with TreeSHAP attributions of the fused probability. D4_V was coded at collection time with the full UCI feature rules (Mohammad et al.), which include a suspicious level (0) for SSL state and URL of Anchor; the released app extractor returns only 1 or −1 for these two, so D4_V is not an end-to-end test of the live extractor.

## Repository layout

| Folder | Contents |
|---|---|
| `experiments/` | `benchmark-evaluation.ipynb`: grouped evaluation of all models, DWGF and BER-style selection. `dwgf-convergence.ipynb`: optimizer convergence checks. `neural.py`: TabNet and CNN–LSTM baselines. `rowwise_check.py`: comparison on a random row-wise UCI split. `paired_tests.py`: grouped sign-flip tests with Holm adjustment. `d4v/`: D4_V alignment and evaluation, SHAP attributions and latency. |
| `results/` | Outputs reported in the paper: metrics, paired tests, split membership, row-level test predictions, convergence traces, D4_V, SHAP and latency results. |
| `manuscript/` | Manuscript PDF and LaTeX source (Wiley USG template, compile with XeLaTeX and BibTeX). |
| `data/` | Where to place the public datasets (not redistributed; see `data/README.md`). |

## Reproducing the results

Python 3.12 is used throughout.

```console
$ pip install -r experiments/requirements.txt
$ set PHISHING_DATA_DIR=data          # Windows; use export PHISHING_DATA_DIR=data elsewhere
$ jupyter nbconvert --to notebook --execute experiments/benchmark-evaluation.ipynb
$ jupyter nbconvert --to notebook --execute experiments/dwgf-convergence.ipynb
$ python experiments/paired_tests.py results/test-predictions.csv paired-tests.csv
$ python experiments/rowwise_check.py "data/Training Dataset.arff" rowwise-check.json
$ python experiments/d4v/d4v_eval.py "data/Training Dataset.arff" "data/Phishing Detection External Evaluation Dataset (1000 URLs).csv" results/split_membership.csv d4v-out
$ python experiments/d4v/shap_latency.py "data/Training Dataset.arff" "data/Phishing Detection External Evaluation Dataset (1000 URLs).csv" results/split_membership.csv d4v-out
```

- Set `PHISHING_EXPORT_DIR` before running the benchmark notebook to write its metrics, predictions and split membership to files.
- `neural.py` needs PyTorch 2.5.1 and pytorch-tabnet 4.1.0. GPU results can differ slightly between environments.
- Labels use 1 for phishing throughout. In the result files, "Gradient fusion 3 (tuned)" is DWGF and "Uniform 3 (tuned)" is its threshold-tuned equal-weight control.
