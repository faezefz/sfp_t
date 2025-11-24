## Repo-specific Copilot instructions

This repository contains scripts and notebooks for building classical ML models and using reinforcement learning to select models for defect prediction datasets (see `Datasets/`). Below are concise, actionable notes to make an AI coding assistant immediately productive.

- Entry points
  - Primary working code is in `extra/functions.py` and `functions3.py`.
  - Notebooks (e.g. `Camel_lab.ipynb`, `lab.ipynb`, `rep3_final.ipynb`) are the most common way the author runs experiments.
  - `extra/main.py` is currently empty — there is no single CLI runner; prefer updating or creating a small script that calls `preprocess(...)`, model-building and `ppo(...)` as needed.

- Big-picture architecture
  - Data ingestion: CSV datasets live under `Datasets/<project>/*.csv`. `extra/functions.py::process_dataset` and `preprocess` consolidate train/test CSVs.
  - Feature pipeline: feature selection uses mutual information (`Feature_Selection`), optional autoencoder-based reduction (`reduce_dimensions_with_autoencoder`), and scaling via `MinMaxScaler` / `StandardScaler`.
  - Model training: many helper functions build classifiers using `sklearn` + `RandomizedSearchCV` (see `build_model`, `build_model_all_models`, `process_and_build_models_on_differenet_fetures`). Models are stored as Python objects (no fixed artifact layout).
  - Resampling & subsets: oversampling is done with `imblearn.SMOTE` (with a fallback to `RandomOverSampler`), and subsets are created either by bootstrap (`Create_Subsets`) or KMeans (`make_subsets_using_kmeans`).
  - RL layer: multiple Gym environments are implemented (e.g. `CustomEnv`, `CustomEnv2` in `functions3.py`, and `DataFrameEnv` in `extra/functions.py`) to let an RL agent (stable-baselines3 PPO) select which trained model to use per-row.
  - Experiment tracking: `functions3.py` sets `MLFLOW_TRACKING_URI = http://127.0.0.1:5000` and uses `mlflow.sklearn.autolog()` when re-training selected models. MLflow is expected for runs if available.

- Developer workflows (how the author runs things)
  - Typical flow (not a scripted runner):
    1. Call `preprocess(train_paths, test_path)` to get features, train/val/test splits.
    2. Build models with `process_and_build_models_for_clusters` / `build_model` / `process_and_build_models_on_differenet_fetures`.
    3. Create an env from the validation set and call `ppo(...)` (in `extra/functions.py`) to train an RL policy that selects models.
  - Notebooks are used to orchestrate the steps — search for calls to `preprocess`, `build_model`, or `ppo` when adding features or debugging run logic.

- Project-specific conventions and important patterns
  - Column conventions: binary label column is named `bug` across datasets and functions — many routines drop or expect this column. Changing its name requires mass edits.
  - Scaling: the code fits scalers on the concatenated train+test data in order to preserve ratios across datasets. Look for `scaler.fit(data...)` in preprocess functions.
  - Over/under-sampling defensive logic: `resample()` calculates `n_neighbors` from the minority class size and falls back to `RandomOverSampler` when SMOTE can't be used. Reuse this helper where appropriate.
  - Models are often selected by thresholding `RandomizedSearchCV` best score (e.g. `if score > 0.8`), so automated pruning may invalidate experiments — preserve this behavior unless the experiment intends otherwise.

- Integration points & external dependencies
  - ML libraries: scikit-learn, imbalanced-learn, pandas, numpy, joblib.
  - RL: stable-baselines3 (PPO) and gymnasium; environments in this repo use gymnasium's API (step returns observation, reward, done, truncated, info).
  - Deep learning: PyTorch is used in `extra/functions.py` for the autoencoder reduction path.
  - Tracking: MLflow (default URI: http://127.0.0.1:5000) — ensure the tracking server is reachable if MLflow is expected.

- Quick actionable examples (where to edit / what to call)
  - Run preprocessing in a new script or notebook cell:

    from extra.functions import preprocess
    features, X_train, y_train, train_data, val_data, X_test, y_test = preprocess(['Datasets/Camel/camel-1.0.csv'], 'Datasets/Camel/camel-1.2.csv')

  - Build a small set of models and save them (example uses `build_model` / `process_and_build_models_for_clusters`):

    from extra.functions import process_and_build_models_for_clusters
    trained_models = process_and_build_models_for_clusters(train_data, n=5)

  - Create env and train PPO (see `ppo` in `extra/functions.py`):

    from extra.functions import ppo
    rl_model, results, states_df = ppo(num_bins=100, val_data=val_data, X_test=X_test, y_test=y_test, trained_models=trained_models, features=features)

- Notes for PRs and edits
  - Changing the label column name or dataset layout requires updates in multiple helpers (`preprocess`, `process_dataset`, env classes). Point reviewers to `bug` usages.
  - If you add a CLI entrypoint, place it in `extra/main.py` with a small orchestrator that imports the functions — keep notebooks unchanged unless the edit is experimental.

If anything here is unclear or you'd like more detail (for example, a recommended CLI, a condensed unit-test for `preprocess`, or an example MLflow run), tell me which part to expand and I will iterate. 
