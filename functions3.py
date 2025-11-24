from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import Lasso
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def Feature_Selection(X, y):
    features = {}
    
    # using mutual_info
    mi = mutual_info_classif(X, y, random_state=42)
    mi_df = pd.DataFrame(mi, index=X.columns, columns=['MI'])
    mi_df = mi_df.sort_values(by='MI', ascending=False)
    selected_features_mi = mi_df[mi_df['MI'] > 0].index.tolist()  
    features['mi'] = selected_features_mi
    print(f'features selected by mi = {selected_features_mi}')
    
    # using lasso
    lasso = Lasso(alpha=0.01, random_state=42)
    lasso.fit(X, y)
    selected_features_lasso = X.columns[np.where(lasso.coef_ != 0)].tolist()
    features['lasso'] = selected_features_lasso
    print("Selected Features by lasso: ", selected_features_lasso)

    # using Decision Tree Model
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X, y)
    importances = model.feature_importances_
    selected_features_dt = X.columns[importances > 0].tolist()
    features['dt'] = selected_features_dt
    print("Selected Features by Decision Tree: ", selected_features_dt)
    
    # using Random Forest Model
    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)
    importances = model.feature_importances_
    selected_features_rf = X.columns[importances > 0].tolist()
    features['rf'] = selected_features_rf
    print("Selected Features by Random Forest: ", selected_features_rf)
    
    return features


def scale_dataset(scaler, dataset, columns):
    X = dataset[columns]
    y = dataset['bug']
    dataset_scaled = scaler.transform(X)

    df_scaled = pd.DataFrame(dataset_scaled, columns=columns)
    df_scaled['bug'] = y
    
    return df_scaled


def scale_X(scaler, X):
    dataset_scaled = scaler.transform(X)
    df_scaled = pd.DataFrame(dataset_scaled, columns=X.columns.to_list())
    return df_scaled


from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, recall_score, explained_variance_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, VotingClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import RidgeClassifier, LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from itertools import combinations
from sklearn.preprocessing import StandardScaler


def process_and_build_models_on_differenet_fetures(X, y):
    
    trained_models = {}
    features_list = {}
    
    model_counter = 0  
    for r in range(len(X.columns) - 2, len(X.columns) + 1):  
        for subset in combinations(X.columns.to_list(), r):
            selected_features = list(subset)
            X_train_subset = X[selected_features]
            models = {
                'LogisticRegression': LogisticRegression(solver='liblinear', max_iter=10000, random_state=42),
                'SVC': SVC(random_state=42),
                'MLPClassifier': MLPClassifier(max_iter=100000, random_state=42, early_stopping=True, validation_fraction=0.1, n_iter_no_change=10),  
                'RandomForestClassifier': RandomForestClassifier(random_state=42),
                'GradientBoostingClassifier': GradientBoostingClassifier(random_state=42),
                'DecisionTreeClassifier': DecisionTreeClassifier(random_state=42),
                'KNeighborsClassifier': KNeighborsClassifier(n_jobs=-1),
                'GaussianNB': GaussianNB(),
                'AdaBoostClassifier': AdaBoostClassifier(random_state=42),
                'BaggingClassifier': BaggingClassifier(random_state=42),
                'LDA': LDA(),
                'RidgeClassifier': RidgeClassifier(random_state=42)
            }
            params = {
                'LogisticRegression': {
                    'penalty': ['l1', 'l2'],
                    'C': [0.01, 0.1, 1, 10, 100]
                },
                'SVC': {
                    'C': [0.1, 1, 10],
                    'kernel': ['linear', 'rbf'],
                    'gamma': ['scale', 'auto']
                },
                'MLPClassifier': {
                    'hidden_layer_sizes': [(4,), (4,4), (4,4,4)],
                    'activation': ['relu', 'tanh'],
                    'alpha': [0.0001, 0.001, 0.01, 0.1]
                },
                'RandomForestClassifier': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [None, 5, 10],
                    'min_samples_split': [2, 5]  
                },
                'GradientBoostingClassifier': {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.05, 0.1],
                    'max_depth': [3, 5]
                },
                'DecisionTreeClassifier': {
                    'criterion': ['gini', 'entropy'],
                    'max_depth': [None, 5, 10],
                    'min_samples_split': [2, 5]
                },
                'KNeighborsClassifier': {
                    'n_neighbors': [3, 5, 7, 9]
                },
                'KNeighborsClassifier': {
                    'n_neighbors': [3, 5, 10, 15],
                    'weights': ['uniform', 'distance'],
                    'algorithm': ['auto', 'ball_tree', 'kd_tree', 'brute']
                },
                'GaussianNB': {},  
                'AdaBoostClassifier': {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 1]
                },
                'BaggingClassifier': {
                    'n_estimators': [50, 100, 200],
                    'max_samples': [0.5, 0.8, 1.0],
                    'max_features': [0.5, 0.8, 1.0]
                },
                'LDA': {
                    'solver': ['svd', 'lsqr'],
                    'n_components': [1]  
                },
                'RidgeClassifier': {
                    'alpha': [0.01, 0.1, 1, 10]
                }
            }
            
            print(f'training on features: {selected_features}')
            for j in range(len(models)):
                name, model = list(models.items())[j]
                try:
                    random_search = RandomizedSearchCV(
                        estimator=model,
                        param_distributions=params[name],
                        n_iter=5,
                        scoring='f1',   #Parameter
                        cv=3, 
                        verbose=0,
                        random_state=42,
                        n_jobs=-1,
                        error_score='raise'
                    )
                    
                    random_search.fit(X_train_subset, y)
                    best_model = random_search.best_estimator_

                except Exception as e:
                    print(f"Error with {name}: {e}. Using default model.")
                    best_model = model.fit(X_train_subset, y)
                

                trained_models[model_counter] = best_model  
                features_list[model_counter] = selected_features 
                model_counter += 1

    return trained_models, features_list

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import DBSCAN
from imblearn.over_sampling import SMOTE
import mlflow
import os

os.environ['MLFLOW_TRACKING_URI'] = "http://127.0.0.1:5000"

def process_and_build_models_on_differenet_scoring(X_train, y_train, X_val, y_val):
    # resample train data
    smote = SMOTE(random_state=42, k_neighbors=3)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    
    all_models = []
    trained_models = {}
    features_list = {}
    model_counter = 0
    scorings = [
    'roc_auc_ovo_weighted', 'recall', 
    'roc_auc_ovr_weighted', 'precision_micro', 'precision_weighted',
    'jaccard', 'roc_auc_ovr', 'mutual_info_score', 'matthews_corrcoef',
     'homogeneity_score', 'f1_macro', 'normalized_mutual_info_score', 'neg_negative_likelihood_ratio', 'f1', 
     'adjusted_mutual_info_score', 'recall_weighted', 'precision_macro', 
     'completeness_score', 'v_measure_score', 'jaccard_macro', 'precision', 'top_k_accuracy', 'accuracy', 'f1_micro', 
     'roc_auc_ovo', 'r2', 'recall_macro', 'rand_score', 'average_precision', 'roc_auc',
      'adjusted_rand_score', 'balanced_accuracy', 'jaccard_weighted', 'explained_variance', 
      'jaccard_micro', 'positive_likelihood_ratio', 'recall_micro', 'f1_weighted']

    models = {
        'LogisticRegression': LogisticRegression(solver='liblinear', max_iter=10000, random_state=42),
        'SVC': SVC(random_state=42),
        'MLPClassifier': MLPClassifier(max_iter=100000, random_state=42, early_stopping=True, validation_fraction=0.1, n_iter_no_change=10),  
        'RandomForestClassifier': RandomForestClassifier(random_state=42),
        'GradientBoostingClassifier': GradientBoostingClassifier(random_state=42),
        'DecisionTreeClassifier': DecisionTreeClassifier(random_state=42),
        'KNeighborsClassifier': KNeighborsClassifier(n_jobs=-1),
        'GaussianNB': GaussianNB(),
        'AdaBoostClassifier': AdaBoostClassifier(random_state=42),
        'BaggingClassifier': BaggingClassifier(random_state=42),
        'LDA': LDA(),
        'RidgeClassifier': RidgeClassifier(random_state=42)
    }
    params = {
        'LogisticRegression': {
            'penalty': ['l1', 'l2'],
            'C': [0.01, 0.1, 1, 10, 100]
        },
        'SVC': {
            'C': [0.1, 1, 10],
            'kernel': ['linear', 'rbf'],
            'gamma': ['scale', 'auto']
        },
        'MLPClassifier': {
            'hidden_layer_sizes': [(4,), (4,4), (4,4,4)],
            'activation': ['relu', 'tanh'],
            'alpha': [0.0001, 0.001, 0.01, 0.1]
        },
        'RandomForestClassifier': {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 5, 10],
            'min_samples_split': [2, 5]  
        },
        'GradientBoostingClassifier': {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [3, 5]
        },
        'DecisionTreeClassifier': {
            'criterion': ['gini', 'entropy'],
            'max_depth': [None, 5, 10],
            'min_samples_split': [2, 5]
        },
        'KNeighborsClassifier': {
            'n_neighbors': [3, 5, 7, 9, 12, 15],
            'weights': ['uniform', 'distance'],
            'algorithm': ['auto', 'ball_tree', 'kd_tree', 'brute']
        },
        'GaussianNB': {},  
        'AdaBoostClassifier': {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 1]
        },
        'BaggingClassifier': {
            'n_estimators': [50, 100, 200],
            'max_samples': [0.5, 0.8, 1.0],
            'max_features': [0.5, 0.8, 1.0]
        },
        'LDA': {
            'solver': ['svd', 'lsqr'],
            'n_components': [1]  
        },
        'RidgeClassifier': {
            'alpha': [0.01, 0.1, 1, 10]
        }
    }
            
    for j in range(len(models)):
        name, model = list(models.items())[j]
        for score in scorings:
            try:
                random_search = RandomizedSearchCV(
                    estimator=model,
                    param_distributions=params[name],
                    n_iter=5,
                    scoring=score,   #Parameter
                    cv=3, 
                    verbose=0,
                    random_state=42,
                    n_jobs=-1,
                    error_score='raise'
                )
                
                random_search.fit(X_train_resampled, y_train_resampled)
                best_model = random_search.best_estimator_

                all_models.append(best_model)

                print(f"Model {name} built successfully, scoring: {score}")

            except Exception as e:
                print(f"Error with {name} and scoring {score}: {e}.")
    metrics = []
    for i in range(len(all_models)):
        y_pred = all_models[i].predict(X_val)
        acc = accuracy_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred)
        p = precision_score(y_val, y_pred)
        r = recall_score(y_val, y_pred)
        ev = explained_variance_score(y_val, y_pred)
        auc = roc_auc_score(y_val, y_pred)

        metrics.append([acc, f1, p, r, ev, auc])

    metrics = np.array(metrics)

    print(metrics)

    scaler = StandardScaler()
    metrics_scaled = scaler.fit_transform(metrics)

    dbscan = DBSCAN(eps=0.5, min_samples=2)
    clusters = dbscan.fit_predict(metrics_scaled)

    unique_clusters = set(clusters)

    for cluster in unique_clusters:
        if cluster != -1: 
            print(f"Models in cluster {cluster}:")
            
            models_in_cluster = [i for i in range(len(clusters)) if clusters[i] == cluster]
            print(models_in_cluster)
            
            selected_model = models_in_cluster[0] 
            print(f"Selected model from cluster {cluster}: {selected_model}")

            trained_models[model_counter] = all_models[selected_model]
            features_list[model_counter] = X_train.columns.to_list()
            model_counter += 1


    X = pd.concat([X_train, X_val], axis=0)
    y = pd.concat([y_train, y_val], axis=0)

    X_resampled, y_resampled = smote.fit_resample(X, y)

    new_trained_models = {}
    for i, model in trained_models.items():
            # mlflow.start_run()
            # mlflow.sklearn.autolog()
            new_model = model.fit(X_resampled, y_resampled)
            # mlflow.end_run()
            new_trained_models[i] = new_model

    return new_trained_models, features_list



import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, f1_score, matthews_corrcoef



class CustomEnv(gym.Env):
    def __init__(self, X_rl, y_rl, trained_models, features_list):
        super(CustomEnv, self).__init__()
        self.X = X_rl
        self.y = y_rl
        self.n_features = len(self.X.columns)
        self.preds = [0] * len(self.y)
        self.num_steps = len(X_rl)
        self.current_step = 0
        self.trained_models = trained_models
        self.features_list = features_list
        self.score = 0
        self.terminated = False

        self.action_space = spaces.Discrete(len(trained_models))
        self.observation_space = spaces.Box(low=-5, high=5, shape=(self.n_features,), dtype=np.float64)


        self.random_state = 42
        np.random.seed(self.random_state)
        
        
    def step(self, action):
        # observation: next state after doing an action
        # terminated: end of the game winner or loser!
        # truncated: end of time or steps
        truncated = False
        info = {}
        score = f1_score(self.preds, self.y)

        if score == 1:
            truncated = True
            self.terminated = True
            print(f'score = {score}')

        if self.current_step == self.num_steps - 1 :
            self.terminated = True
            next_step = 0

        else :
            self.terminated = False
            next_step = self.current_step + 1
        
        row_series = self.X.iloc[self.current_step]
        bug = self.y.iloc[self.current_step]
        observation = np.array([round(value, 8) for value in row_series], dtype=np.float64)

        model = self.trained_models[action]
        row = pd.DataFrame(row_series[self.features_list[action]].values.reshape(1, -1), columns=self.features_list[action])
        pred = int(model.predict(row))

        self.preds[self.current_step] = pred
        bonus = 0

        # if score > self.score:
        #     self.score = score
        #     bonus = 0.1 * score
        
   
        reward = 1+bonus if pred == bug else -1+bonus
        if bug==1 and pred == 1:
            reward += 0.1
        elif bug == 0 and pred == 1:
            reward -= 0.1

        #print(f'step : {self.current_step}, reward = {reward}')

        self.current_step = next_step
        
        
        
        return observation, reward, truncated, info
    
    def reset(self, seed=42, options=None):
        super().reset(seed=seed)
        np.random.seed(seed)
        info = {}
        self.current_step = 0
        self.terminated = False
        row = self.X.iloc[self.current_step]
        observation = np.array([round(value, 8) for value in row], dtype=np.float64)

        #print('reset!')
        return observation, info


import torch
import torch.nn as nn
import torch.nn.functional as F
import random

class PolicyNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        torch.manual_seed(42)
        random.seed(42)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim*2)
        self.fc3 = nn.Linear(hidden_dim*2, hidden_dim)
        self.out = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        logits = self.out(x)
        temperature = 0.2
        probs = F.softmax(logits / temperature, dim=-1)
        return probs



def map_to_bin(value, bins):
    return int((value + 20) * (bins - 1))  

def get_state(row, num_bins):
    state = []
    for feature in row:
        state.append(map_to_bin(feature, num_bins))  
    return tuple(state)

def add_to_structure(data_structure, index, row, state, target_value):
    data_structure[index] = (row, state, target_value)


def structure(rl_data, num_bins):
    data_structure = {}
    X_rl = rl_data.drop(columns=['bug'])
    y_rl = rl_data['bug']
    
    for index, row in X_rl.iterrows():
        state = get_state(row, num_bins)
        target_value = y_rl[index]
        add_to_structure(data_structure, index, row, state, target_value)

    return data_structure
class CustomEnv2(gym.Env):
    def __init__(self, rl_data, trained_models, features_list, num_bins):
        super(CustomEnv2, self).__init__()
        self.df = rl_data
        self.X = rl_data.drop(columns=['bug'])
        self.y = rl_data['bug']
        self.n_features = len(self.X.columns)
        self.preds = [0] * len(self.y)
        self.num_steps = len(rl_data)
        self.current_step = 0
        self.trained_models = trained_models
        self.features_list = features_list
        self.score = matthews_corrcoef(self.y, self.preds)
        self.loop = []

        self.strucured_data = structure(rl_data, num_bins)
        self.action_space = spaces.Discrete(len(trained_models))
        self.observation_space = spaces.Box(low=0, high=(num_bins-1)*40, shape=(self.n_features,), dtype=np.uint16)
        self.states = {}

        self.random_state = 42
        np.random.seed(self.random_state)
        
        
    def step(self, action):
        # observation: next state after doing an action
        # terminated: end of the game winner or loser!
        # truncated: end of time or steps
        truncated = False
        info = {}
        bonus = 0
        if self.current_step == self.num_steps - 1 :
            terminated = True
            next_step = 0
            score = matthews_corrcoef(self.preds, self.y)
            if score == 1:
                truncated = True
                print('score = 1 :)')
            bonus = 100*(self.score - score)
            if score > self.score:
                self.score = score
                print(f'score = {self.score}')
        else :
            terminated = False
            next_step = self.current_step + 1
        row, state, target_value = self.strucured_data[self.current_step]
        _, observation, _ = self.strucured_data[next_step]
        observation = np.array(observation, dtype=np.uint16)
        state = np.array(state, dtype=np.uint16)
        model = self.trained_models[action]
        row = pd.DataFrame(row[self.features_list[action]].values.reshape(1, -1), columns=self.features_list[action])
        pred = int(model.predict(row))

        self.preds[self.current_step] = pred

        reward = 1 if pred == self.y[self.current_step] else -1
        reward += bonus
        self.current_step = next_step
        #print(f'step : {self.current_step}, reward = {reward}')
        return observation, reward, terminated, truncated, info
    
    def reset(self, seed=42, options=None):
        super().reset(seed=seed)
        info = {}
        _, observation, _ = self.strucured_data[0]
        observation = np.array(observation, dtype=np.uint16)
        self.current_step = 0
        #print('reset!')
        return observation, info
    


from typing import Any, Dict, Tuple, Union
from stable_baselines3.common.logger import HumanOutputFormat, KVWriter, Logger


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


