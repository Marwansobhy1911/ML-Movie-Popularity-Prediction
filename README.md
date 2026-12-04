# Movie Popularity Prediction

This coursework explores two questions about the same movie metadata. How close can a model get to a movie's popularity score? And how reliably can it assign a movie to one of four popularity bands? The repository contains the training code, both experiment reports and a desktop interface for working with saved models.

| Experiment | Output | Implementation | Report |
| --- | --- | --- | --- |
| Regression | Numeric popularity score | [ms1.py](ms1.py) | [Regression report](Report%201.pdf) |
| Classification | Very Low, Low, Medium or High | [ms2.py](ms2.py) | [Classification report](Report%202.pdf) |

The training scripts combine text features built with TF-IDF and structured movie metadata. The regression experiment evaluates prediction error and R². The classification experiment compares linear and tree-based models and reports class-level metrics so performance on less common bands is visible.

## Reproduce the experiments

Use a Python environment with Tk support. From the repository root:

```shell
python -m pip install pandas numpy scipy scikit-learn xgboost lightgbm catboost optuna matplotlib seaborn customtkinter
```

Training requires the original course file `train_data.csv`, which is distributed separately from this repository. Place it in the working directory. The scripts expect the original column names, including `popularity`, `quality`, `status`, and the movie metadata used for feature engineering.

```shell
python ms1.py
python ms2.py
python guiiii.py
```

The training scripts write `ms1_pipeline.pkl` and `MS2_pipeline.pkl`. The desktop UI accepts saved pipelines and CSV inputs for the corresponding task. To review the work without the course dataset, start with the two reports above.
