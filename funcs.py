import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError

def Feature_Selection(X, y,
                      mi_threshold=0.0,
                      use_logistic_l1=True,
                      l1_C=1.0,
                      tree_threshold=0.0,
                      rf_threshold=0.0,
                      random_state=42,
                      n_jobs=-1):
    # X: DataFrame, y: array-like
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)
    y_arr = np.asarray(y).ravel()
    features = {}

    # MI
    mi = mutual_info_classif(X, y_arr, random_state=random_state)
    mi_df = pd.DataFrame(mi, index=X.columns, columns=['MI']).sort_values('MI', ascending=False)
    features['mi'] = mi_df[mi_df['MI'] > mi_threshold].index.tolist()

    # L1 logistic
    if use_logistic_l1:
        clf = LogisticRegression(penalty='l1', solver='saga', C=l1_C,
                                 random_state=random_state, max_iter=5000, n_jobs=n_jobs)
        clf.fit(X, y_arr)
        coef = np.abs(clf.coef_).sum(axis=0)
        features['logistic_l1'] = X.columns[coef != 0].tolist()
    else:
        features['logistic_l1'] = []

    # Decision Tree
    dt = DecisionTreeClassifier(random_state=random_state)
    dt.fit(X, y_arr)
    importances_dt = dt.feature_importances_
    features['dt'] = X.columns[importances_dt > tree_threshold].tolist()

    # Random Forest
    rf = RandomForestClassifier(random_state=random_state, n_jobs=n_jobs)
    rf.fit(X, y_arr)
    importances_rf = rf.feature_importances_
    features['rf'] = X.columns[importances_rf > rf_threshold].tolist()

    return features


def scale_dataset(scaler, dataset, columns, fit_scaler=False):
    # dataset: DataFrame with 'bug' column
    if not isinstance(dataset, pd.DataFrame):
        raise ValueError("dataset must be a pandas DataFrame")
    X = dataset.loc[:, columns]
    if fit_scaler:
        scaler = scaler.fit(X)
    try:
        scaled = scaler.transform(X)
    except Exception:
        raise NotFittedError("Scaler not fitted. Set fit_scaler=True or pass a fitted scaler.")
    df = pd.DataFrame(scaled, columns=columns, index=X.index)
    df['bug'] = dataset.loc[:, 'bug'].values
    return df


def scale_X(scaler, X, fit_scaler=False):
    # X: DataFrame or array-like
    X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    if fit_scaler:
        scaler = scaler.fit(X_df)
    try:
        scaled = scaler.transform(X_df)
    except Exception:
        raise NotFittedError("Scaler not fitted. Set fit_scaler=True or pass a fitted scaler.")
    return pd.DataFrame(scaled, columns=X_df.columns, index=X_df.index)


import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, explained_variance_score, roc_auc_score)
from sklearn.cluster import DBSCAN
from imblearn.over_sampling import SMOTE
from sklearn.utils import all_estimators
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              AdaBoostClassifier, BaggingClassifier)
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.neighbors import KNeighborsClassifier
try:
    from sklearn.metrics import SCORERS
except Exception:
    from sklearn.metrics import get_scorer_names
    SCORERS = {name: None for name in get_scorer_names()}

def process_and_build_models_on_differenet_scoring(X_train, y_train, X_val, y_val,
                                                   smote_k=3, n_iter=5, cv=3,
                                                   random_state=42, n_jobs=-1):
    # resample
    smote = SMOTE(random_state=random_state, k_neighbors=smote_k)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

    # candidate models and params (kept as in original but minimal)
    models = {
        'LogisticRegression': LogisticRegression(solver='liblinear', max_iter=10000, random_state=random_state),
        'SVC': SVC(random_state=random_state, probability=True),
        'MLPClassifier': MLPClassifier(max_iter=100000, random_state=random_state, early_stopping=True, validation_fraction=0.1, n_iter_no_change=10),
        'RandomForestClassifier': RandomForestClassifier(random_state=random_state),
        'GradientBoostingClassifier': GradientBoostingClassifier(random_state=random_state),
        'DecisionTreeClassifier': DecisionTreeClassifier(random_state=random_state),
        'KNeighborsClassifier': KNeighborsClassifier(n_jobs=n_jobs),
        'GaussianNB': GaussianNB(),
        'AdaBoostClassifier': AdaBoostClassifier(random_state=random_state),
        'BaggingClassifier': BaggingClassifier(random_state=random_state),
        'LDA': LDA(),
        'RidgeClassifier': RidgeClassifier(random_state=random_state)
    }

    params = {
        'LogisticRegression': {'penalty': ['l1','l2'], 'C': [0.01,0.1,1,10,100]},
        'SVC': {'C': [0.1,1,10], 'kernel': ['linear','rbf'], 'gamma': ['scale','auto']},
        'MLPClassifier': {'hidden_layer_sizes': [(4,),(4,4),(4,4,4)], 'activation': ['relu','tanh'], 'alpha': [1e-4,1e-3,1e-2,1e-1]},
        'RandomForestClassifier': {'n_estimators':[50,100,200], 'max_depth':[None,5,10], 'min_samples_split':[2,5]},
        'GradientBoostingClassifier': {'n_estimators':[50,100,200], 'learning_rate':[0.01,0.05,0.1], 'max_depth':[3,5]},
        'DecisionTreeClassifier': {'criterion':['gini','entropy'], 'max_depth':[None,5,10], 'min_samples_split':[2,5]},
        'KNeighborsClassifier': {'n_neighbors':[3,5,7,9,12,15], 'weights':['uniform','distance'], 'algorithm':['auto','ball_tree','kd_tree','brute']},
        'GaussianNB': {},
        'AdaBoostClassifier': {'n_estimators':[50,100,200], 'learning_rate':[0.01,0.1,1]},
        'BaggingClassifier': {'n_estimators':[50,100,200], 'max_samples':[0.5,0.8,1.0], 'max_features':[0.5,0.8,1.0]},
        'LDA': {'solver':['svd','lsqr'], 'n_components':[1]},
        'RidgeClassifier': {'alpha':[0.01,0.1,1,10]}
    }

    # filter scorers to available sklearn scorers to avoid invalid names
    candidate_scorers = [
        'accuracy','f1_macro','f1_micro','f1_weighted','precision','precision_macro','precision_micro',
        'recall','recall_macro','recall_micro','roc_auc','average_precision','balanced_accuracy'
    ]
    scorings = [s for s in candidate_scorers if s in SCORERS]

    all_models = []
    for name, model in models.items():
        param_dist = params.get(name, {})
        for score in scorings:
            try:
                rs = RandomizedSearchCV(
                    estimator=model,
                    param_distributions=param_dist,
                    n_iter=max(1, min(n_iter, 20)),
                    scoring=score,
                    cv=cv,
                    random_state=random_state,
                    n_jobs=n_jobs,
                    error_score=np.nan
                )
                rs.fit(X_train_resampled, y_train_resampled)
                best = rs.best_estimator_
                all_models.append(best)
            except Exception:
                continue

    # compute metrics on validation set
    metrics = []
    for m in all_models:
        try:
            y_pred = m.predict(X_val)
        except Exception:
            continue
        # handle binary vs multiclass for roc_auc
        try:
            auc = roc_auc_score(y_val, m.predict_proba(X_val), multi_class='ovr') if hasattr(m, "predict_proba") else roc_auc_score(y_val, m.decision_function(X_val), multi_class='ovr')
        except Exception:
            try:
                auc = roc_auc_score(y_val, y_pred, multi_class='ovr')
            except Exception:
                auc = np.nan
        # use macro f1 for stability
        acc = accuracy_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred, average='macro')
        p = precision_score(y_val, y_pred, average='macro', zero_division=0)
        r = recall_score(y_val, y_pred, average='macro', zero_division=0)
        ev = explained_variance_score(y_val, y_pred) if len(np.unique(y_val)) > 1 else np.nan
        metrics.append([acc, f1, p, r, ev, auc])

    if len(metrics) == 0:
        return {}, {}

    metrics = np.array(metrics, dtype=float)
    scaler = StandardScaler()
    metrics_scaled = scaler.fit_transform(np.nan_to_num(metrics, nan=0.0, posinf=0.0, neginf=0.0))

    dbscan = DBSCAN(eps=0.5, min_samples=2)
    clusters = dbscan.fit_predict(metrics_scaled)
    trained_models = {}
    model_counter = 0

    for cl in set(clusters):
        if cl == -1:
            continue
        idxs = np.where(clusters == cl)[0].tolist()
        if not idxs:
            continue
        sel = idxs[0]
        trained_models[model_counter] = all_models[sel]
        model_counter += 1

    # retrain selected models on combined data
    X_comb = pd.concat([X_train, X_val], axis=0)
    y_comb = pd.concat([y_train, y_val], axis=0)
    X_resampled_all, y_resampled_all = smote.fit_resample(X_comb, y_comb)

    new_trained_models = {}
    for i, m in trained_models.items():
        try:
            new_m = m.fit(X_resampled_all, y_resampled_all)
            new_trained_models[i] = new_m
        except Exception:
            continue

    return new_trained_models

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F
import random

class CustomEnv(gym.Env):
    def __init__(self, X_rl, y_rl, trained_models, seed=42):
        super().__init__()
        self.X = X_rl.reset_index(drop=True)
        self.y = y_rl.reset_index(drop=True)
        self.features = X_rl.columns.tolist()
        self.n_features = self.X.shape[1]
        self.num_steps = len(self.X)
        self.trained_models = trained_models
        self.preds = [0] * self.num_steps
        self.current_step = 0
        self.action_space = spaces.Discrete(len(trained_models))
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(self.n_features,), dtype=np.float64)

        self.seed = seed
        np.random.seed(self.seed)
        random.seed(self.seed)

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError("invalid action")

        row_series = self.X.iloc[self.current_step]
        bug = int(self.y.iloc[self.current_step])
        observation = np.array([round(float(v), 8) for v in row_series], dtype=np.float64)

        model = self.trained_models[action]

        row = pd.DataFrame([row_series.loc[self.features].values], columns=self.features)
        pred = int(model.predict(row)[0])

        self.preds[self.current_step] = pred

        bonus = 0.0
        reward = 1.0 + bonus if pred == bug else -1.0 + bonus
        if bug == 1 and pred == 1:
            reward += 0.1
        elif bug == 0 and pred == 1:
            reward -= 0.1

        terminated = False
        truncated = False

        # advance step
        if self.current_step >= self.num_steps - 1:
            truncated = True
            terminated = True
        else:
            self.current_step += 1

        # compute score (use average appropriate for binary/multi)
        try:
            score = f1_score(self.y, self.preds, average='binary')
        except Exception:
            score = f1_score(self.y, self.preds, average='macro')

        if score == 1.0:
            terminated = True
            truncated = True

        info = {}
        return observation, float(reward), terminated, truncated, info

    def reset(self, seed=None, options=None):
        if seed is None:
            seed = self.seed
        super().reset(seed=seed)
        np.random.seed(seed)
        random.seed(seed)
        self.current_step = 0
        self.preds = [0] * self.num_steps
        row = self.X.iloc[self.current_step]
        observation = np.array([round(float(v), 8) for v in row], dtype=np.float64)
        info = {}
        return observation, info


class PolicyNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, seed=42):
        super().__init__()
        torch.manual_seed(seed)
        random.seed(seed)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.fc3 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.out = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        logits = self.out(x)
        temperature = 0.5
        probs = F.softmax(logits / temperature, dim=-1)
        return probs
    

import os
import random
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import mlflow
from stable_baselines3.common.logger import HumanOutputFormat, Logger
from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, f1_score
from typing import Any, Dict, Tuple, Union
from stable_baselines3.common.logger import HumanOutputFormat, Logger, KVWriter

class MLflowOutputFormat(KVWriter):
    """
    Dumps key/value pairs into MLflow's numeric format.
    """

    def write(
        self,
        key_values: Dict[str, Any],
        key_excluded: Dict[str, Union[str, Tuple[str, ...]]],
        step: int = 0,
    ) -> None:

        for (key, value), (_, excluded) in zip(
            sorted(key_values.items()), sorted(key_excluded.items())
        ):

            if excluded is not None and "mlflow" in excluded:
                continue

            if isinstance(value, np.ScalarType):
                if not isinstance(value, str):
                    mlflow.log_metric(key, value, step)




def train_reinforce(env_class,
                    policy_class,
                    X_rl,
                    y_rl,
                    trained_models,
                    features,
                    experiment_name,
                    artifact_location,
                    models_folder="models",
                    lr=1e-3,
                    num_episodes=2000,
                    test_size=0.3,
                    smote_k=3,
                    seed=42,
                    t=1,
                    patience=2000,
                    device='cpu'):
    """
    Minimal wrapper for the provided training loop.
    Returns: policy_net, history dict
    """
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    loggers = Logger(folder=None, output_formats=[HumanOutputFormat(sys.stdout), MLflowOutputFormat()])

    os.makedirs(models_folder, exist_ok=True)
    mlflow.create_experiment(experiment_name, artifact_location=f"file:///{artifact_location}")

    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    s = seed
    X_rl_train, X_rl_val, y_rl_train, y_rl_val = train_test_split(X_rl, y_rl, test_size=test_size, random_state=s)
    while len(np.unique(y_rl_val)) == 1 or len(np.unique(y_rl_train)) == 1:
        s += 1
        X_rl_train, X_rl_val, y_rl_train, y_rl_val = train_test_split(X_rl, y_rl, test_size=test_size, random_state=s)       
    print(f"seed used for train_test_split: {s}")

    ros = RandomOverSampler(random_state=seed)
    X_rl_resampled, y_rl_resampled = ros.fit_resample(X_rl_train, y_rl_train)

    # smote = SMOTE(random_state=seed, k_neighbors=smote_k)
    # X_rl_resampled, y_rl_resampled = smote.fit_resample(X_rl_train, y_rl_train)

    

    env = env_class(X_rl_resampled, y_rl_resampled, trained_models)
    policy_net = policy_class(input_dim=len(features), hidden_dim=64, output_dim=len(trained_models))
    policy_net.to(device)
    optimizer = optim.Adam(policy_net.parameters(), lr=lr)

    reward_history = []
    accs, aucs, f1s = [], [], []
    best_score = -float('inf')
    wait = 0
    
    for episode in range(num_episodes):
        try:
            terminated = False
            obs, _ = env.reset()
            while not terminated:
                obs_tensor = torch.FloatTensor(obs).to(device)
                probs = policy_net(obs_tensor)
                dist = torch.distributions.Categorical(probs)
                action = dist.sample()
                log_prob = dist.log_prob(action)
                obs, reward, terminated, _, _ = env.step(action.item())
                entropy = dist.entropy()
                loss = -log_prob * reward - 0.01 * entropy

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                reward_history.append(float(reward))

            if episode % t == 0:
                run_name = f"episode_{episode+t}"
                mlflow.start_run(run_name=run_name, experiment_id=mlflow.get_experiment_by_name(experiment_name).experiment_id)

                avg_reward = np.mean(reward_history[-t * len(X_rl_resampled):]) if reward_history else 0.0
                total_reward = np.sum(reward_history) if reward_history else 0.0

                preds = []
                used_models = set()
                for _, row in X_rl_val.iterrows():
                    obs = np.array([round(value, 8) for value in row], dtype=np.float32)
                    obs_tensor = torch.FloatTensor(obs).to(device)
                    probs = policy_net(obs_tensor).detach().cpu().numpy()

                    max_prob = probs.max()
                    threshold = max_prob * 0.3
                    models = [int(a) for a, p in enumerate(probs) if abs(p) > threshold]

                    row_df = pd.DataFrame(row[features].values.reshape(1, -1), columns=features)
                    predictions = []
                    for action in models:
                        model = trained_models[action]
                        predictions.append(model.predict(row_df)[0])
                        used_models.add(action)
                    pred = 1 if np.mean(predictions) >= 0.5 else 0
                    preds.append(pred)

                acc = accuracy_score(y_rl_val, preds)
                precision = precision_score(y_rl_val, preds, zero_division=0)
                recall = recall_score(y_rl_val, preds, zero_division=0)
                auc = roc_auc_score(y_rl_val, preds) if len(np.unique(y_rl_val)) > 1 else 0.0
                f1 = f1_score(y_rl_val, preds, zero_division=0)

                accs.append(acc); aucs.append(auc); f1s.append(f1)

                torch.save(policy_net.state_dict(), f"{models_folder}/reinforce_model_{episode+1}.pt")

                mlflow.log_metric("accuracy", acc, step=episode+1)
                mlflow.log_metric("precision", precision, step=episode+1)
                mlflow.log_metric("recall", recall, step=episode+1)
                mlflow.log_metric("auc", auc, step=episode+1)
                mlflow.log_metric("f1", f1, step=episode+1)
                mlflow.log_metric("avg_reward", avg_reward, step=episode+1)
                mlflow.log_metric("total_reward", total_reward, step=episode+1)
                mlflow.log_param("used_models_count", len(used_models))
                mlflow.log_param("models_used", list(used_models))
                mlflow.log_param("episode", episode+1)
                mlflow.log_param("n_1s", int(preds.count(1)))
                mlflow.log_metric("loss", float(loss.item()), step=episode+1)
                mlflow.log_artifact(f"reinforce_model_{episode+1}.pt", artifact_path="model")
                mlflow.end_run()

                if f1 > best_score:
                    best_score = f1
                    wait = 0
                else:
                    wait += 1
                    if wait >= patience:
                        print("Early stopping triggered.")
                        break

        except Exception as e:
            print(f"Episode {episode+1} failed due to error: {e}")
            mlflow.end_run()
            continue

        

        

    history = {"reward_history": reward_history, "accs": accs, "aucs": aucs, "f1s": f1s}
    return policy_net, history