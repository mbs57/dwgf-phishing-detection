# Datasets

The datasets are public but are not redistributed in this repository. Download them and place the files listed below in this folder, or point `PHISHING_DATA_DIR` (and `PHISHING_UCI_ARFF` for the UCI file) to where they are.

| Paper name | Dataset | File(s) used | Source |
|---|---|---|---|
| D1_U | UCI Phishing Websites | `Training Dataset.arff` | https://doi.org/10.24432/C51W2X |
| D2_M1 | Tan, phishing dataset for machine learning | `Phishing_Legitimate_full.csv` (converted from the published ARFF, see below) | https://doi.org/10.17632/h3cgnj8hft.1 |
| D3_M2 | Vrbančič, phishing websites dataset (full variant) | `dataset_full.csv` (and `dataset_small.csv` for a containment check) | https://doi.org/10.17632/72ptz43s9v.1 |
| D4_V | Phishing Detection External Evaluation Dataset (1,000 URLs) | `Phishing Detection External Evaluation Dataset (1000 URLs).csv` | https://doi.org/10.17632/2ctjcnm9kn.2 |

The benchmark notebook reads all five files. It expects Tan's data as the CSV that pandas writes from the published ARFF, in which `CLASS_LABEL` is stored as the byte-string literals `b'0'` and `b'1'`:

```python
from scipy.io import arff
import pandas as pd
pd.DataFrame(arff.loadarff("Phishing_Legitimate_full.arff")[0]).to_csv("Phishing_Legitimate_full.csv", index=False)
```

The SHA-256 checksums of the exact input files used in the paper are in `results/input_audit.csv`.
