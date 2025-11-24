
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


class Autoencoder(nn.Module):
    def __init__(self, input_dim, encoding_dim):
        super(Autoencoder, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, encoding_dim),
            nn.ReLU(True)
        )
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(encoding_dim, input_dim),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

def set_random_seed(seed):
    # random state
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  
    np.random.seed(seed)
    # for CUDA
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def reduce_dimensions_with_autoencoder(df, encoding_dim=4, epochs=1000, batch_size=256, random_state=42):
    set_random_seed(random_state)

    df_np = np.array(df)

    df_tensor = torch.tensor(df_np, dtype=torch.float32)

    input_dim = df_tensor.shape[1]

    autoencoder = Autoencoder(input_dim, encoding_dim)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(autoencoder.parameters(), lr=0.0007)

    # if GPU available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    autoencoder.to(device)
    df_tensor = df_tensor.to(device)

    # DataLoader for batch training
    dataset = TensorDataset(df_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, worker_init_fn=np.random.seed(random_state))

    # training model
    for epoch in range(epochs):
        for data in dataloader:
            inputs = data[0]
            output = autoencoder(inputs)
            loss = criterion(output, inputs)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        #print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')

    # extracting features
    with torch.no_grad():
        encoded_data = autoencoder.encoder(df_tensor)

    # turn datas to DataFrame
    df_encoded = pd.DataFrame(encoded_data.cpu().numpy(), columns=[f'feature_{i+1}' for i in range(encoding_dim)])
    print(f'features are encoded to {df_encoded.columns.to_list()}')
    
    return df_encoded



from imblearn.over_sampling import SMOTE, RandomOverSampler

def resample(X, y, random_state=42):

    # number of samples in each class
    unique, counts = np.unique(y, return_counts=True)
    minority_count = min(counts)
    n_neighbors = min(5, minority_count - 1)

    # if number of ssmples in minority class is low
    if n_neighbors < 1:
        n_neighbors = 1

    # using RandomOverSampler if number of samples in minority class is too low
    if minority_count <= n_neighbors:
        print(f"Using RandomOverSampler due to low number of samples in the minority class.")
        ros = RandomOverSampler(random_state=random_state)
        X_resampled, y_resampled = ros.fit_resample(X, y)
    else:
        # using Smote for over sampling
        smote = SMOTE(k_neighbors=n_neighbors, random_state=random_state)
        X_resampled, y_resampled = smote.fit_resample(X, y)
    
    return X_resampled, y_resampled


from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import joblib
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

def build_model_2(X_train, y_train, i):
    name, model = list(models.items())[i]
    print(f'model name = {name}')
    print(model)
    model.fit(X_train, y_train)
    
    return name, model

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, f1_score, matthews_corrcoef



def map_to_bin(value, bins):
    return int(value * (bins - 1))  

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

import random


class CustomEnv(gym.Env):
    def __init__(self, rl_data, trained_models, features_list, num_bins):
        super(CustomEnv, self).__init__()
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
        self.observation_space = spaces.Box(low=0, high=num_bins-1, shape=(self.n_features,), dtype=np.uint16)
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


class DataFrameEnv(gym.Env):
    def __init__(self, df, num_actions, trained_models, features, num_bins=100, random_state=42):
        super(DataFrameEnv, self).__init__()
        self.df = df
        self.df['pred'] = 0
        self.X = self.df.drop(columns=['bug', 'pred'])
        self.current_step = 0
        self.num_bins = num_bins
        self.trained_models = trained_models
        self.features = features
        self.seen_states = {}
        # random state
        self.random_state = random_state
        np.random.seed(self.random_state)  

        self.action_space = spaces.Discrete(num_actions)  
        self.observation_space = spaces.Box(low=0, high=num_bins-1, shape=(len(self.X.columns),), dtype=np.int32)
        self.state_code = -1
        self.score = f1_score(self.df['pred'], self.df['bug'])
        self.loop = []

    def reset(self, seed=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.state_code = -1
        self.loop = []
        print('reset')
        #self.acc = accuracy_score(self.df['pred'], self.df['bug'])
        return np.array(self._get_state(self.X.iloc[[self.current_step]])), {}
    

    def step(self, action):
        step = self.current_step
        self.current_step += 1

        self.loop.append(step)

        if self.current_step >= len(self.X):
            done = True
            self.current_step = 0  

        else:
            done = False


        model = self.trained_models[action]  
        row = self.X.iloc[[step]]

        selected_features = self.features[action]
        values = pd.DataFrame(row[selected_features].values.reshape(1, -1), columns=selected_features)
        pred = int(model.predict(values))  

        self.df.loc[step, 'pred'] = pred
        # if pred == self.df.iloc[step]['bug']:
        #     reward = 1
        # else:
        #     reward = -1
        
        #acc = accuracy_score(self.df['pred'], self.df['bug'])
        #aps = average_precision_score(self.df['pred'], self.df['bug'])
        score = f1_score(self.df['pred'], self.df['bug'])
        reward = 10 if self.df.loc[step,'pred'] == self.df.loc[step, 'bug'] else -10
        if score == np.nan:
            score = 0

        loop = False
        if self.loop.count(step) > len(self.trained_models):
            loop = True

        if score < self.score and reward == -10 and not loop:
            self.current_step = 0
            #self.acc = acc
        
        self.score = score

        #reward = reward + score * 10
        next_state = self._get_state(self.X.iloc[[self.current_step]])
        truncated = False

        print(f'step {step}, action={action} pred={pred}, bug={self.df.loc[step, 'bug']}, reward={reward}, score={score}' +
              f', max_score={self.score}')
        return next_state, reward, done, truncated, {}

    def _get_state(self, row):
        state = []
        for feature in row.iloc[0]:
            state.append(map_to_bin(feature, self.num_bins)) 

        if self.state_code > -1:
            if tuple(state) in self.seen_states:
                self.seen_states[tuple(state)]['count'] += 1
            else:
                self.state_code += 1
                self.seen_states[tuple(state)] = { 
                'count': 1,
                'code': self.state_code
            }
                print('new state !')
        else:
            self.state_code = 0
        return tuple(state)

    def render(self):
        print(f"Step: {self.current_step}")



# %%

class DataFrameEnvTest(gym.Env):
    def __init__(self, df, seen_states, num_actions, num_bins=100, random_state=42):
        super(DataFrameEnvTest, self).__init__()
        self.df = df
        self.current_step = 0
        self.num_bins = num_bins

        self.random_state = random_state
        np.random.seed(self.random_state)  

        self.seen_states = seen_states
        self.state_code = -1
        self.action_space = spaces.Discrete(num_actions)  
        self.observation_space = spaces.Box(low=0, high=num_bins-1, shape=(len(self.df.columns),), dtype=np.int32)

    def reset(self, seed=None):
        super().reset(seed=seed)
        self.current_step = 0
        return self._get_state(self.df.iloc[[self.current_step]]), {}

    def step(self, action):
        step = self.current_step
        self.current_step += 1
        if self.current_step >= len(self.df):
            done = True
            self.current_step = 0 
        else:
            done = False

        next_state = self._get_state(self.df.iloc[[self.current_step]])
        truncated = False
        return next_state, 0, done, truncated, {}

    def _get_state(self, row):
        state = []
        for feature in row.iloc[0]:
            state.append(map_to_bin(feature, self.num_bins))  
        if tuple(state) in self.seen_states:
            self.seen_states[tuple(state)]['count'] += 1
        else:
            self.state_code -= 1
            self.seen_states[tuple(state)] = {
            'count': 1,
            'code': self.state_code
        }
        
        return tuple(state)


import os


from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import Lasso
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import numpy as np
import pandas as pd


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

def process_dataset(dataset_paths, test_dataset_path):
    # file existance
    for path in dataset_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Dataset file not found: {path}")

    if not os.path.exists(test_dataset_path):
        raise FileNotFoundError(f"Test dataset file not found: {test_dataset_path}")
    
    # load data
    try:
        dfs = [pd.read_csv(path) for path in dataset_paths]
        dataset = pd.concat(dfs, axis=0, ignore_index=True)
        test_dataset = pd.read_csv(test_dataset_path)
    except Exception as e:
        print(f"Error while loading datasets: {e}")
        return None, None
    
    # check columns
    if not all(dataset.columns == test_dataset.columns):
        raise ValueError("Columns in training and test datasets do not match!")
    
    return dataset, test_dataset


from sklearn.preprocessing import MinMaxScaler

def preprocess_with_autoencoder(train_dataset_paths, test_dataset_path, n_features=4):

    dataset, test_dataset = process_dataset(train_dataset_paths, test_dataset_path)

    data = pd.concat([dataset, test_dataset], axis=0)
    data = data.drop(columns=[col for col in ['version', 'Version'] if col in data])

    # scaling on both train and test to keep ratio
    scaler = MinMaxScaler()
    scaler.fit(data.select_dtypes(include=['float64', 'int64']).drop(
        columns=[col for col in ["bug"] if col in data.select_dtypes(include=['float64', 'int64']).columns]))


    X = scaler.transform(dataset[data.columns].select_dtypes(include=['float64', 'int64']).drop(columns=['bug']))
    X = pd.DataFrame(X, columns=dataset[data.columns].drop(columns=['bug']).select_dtypes(include=['float64', 'int64']).columns)

    y = dataset['bug']

    X_test = scaler.transform(test_dataset[data.columns].select_dtypes(include=['float64', 'int64']).drop(columns=['bug']))
    X_test = pd.DataFrame(X_test, columns=test_dataset[data.columns].drop(columns=['bug']).select_dtypes(include=['float64', 'int64']).columns)
    X_test = X_test[X.columns.to_list()].copy()  

    y_test = test_dataset['bug']

    X['dataset'] = 'train'
    X_test['dataset'] = 'test'
    data =pd.concat([X, X_test], axis=0, ignore_index=True)
    dataset_labels = data['dataset']
    data = data.drop(columns=['dataset'])
    data = reduce_dimensions_with_autoencoder(data, encoding_dim=n_features)

    data['dataset'] = dataset_labels
    X = data[data['dataset'] == 'train'].drop(columns=['dataset'])
    X_test = data[data['dataset'] == 'test'].drop(columns=['dataset'])
    scaler.fit(data.drop(columns=['dataset']))

    X_np = scaler.transform(X)
    X = pd.DataFrame(X_np, columns=X.columns)
    X_test_np = scaler.transform(X_test)
    X_test = pd.DataFrame(X_test_np, columns=X_test.columns)

    X_train, X_val_rl, y_train, y_val_rl = train_test_split(X, y, test_size=0.5, random_state=42)
    X_val, X_rl, y_val, y_rl = train_test_split(X_val_rl, y_val_rl, test_size=0.3, random_state=42)

    X_train = X_train.loc[:, X_train.nunique() > 1]

    features = X.columns.to_list()
    print(f'features encoded and selected : {features}')
    X_val = X_val[features]
    X_rl = X_rl[features]
    X_test = X_test[features]

    X_train_resampled, y_train_resampled = resample(X_train, y_train)
    X_train, y_train = X_train_resampled.copy(), y_train_resampled.copy()

    train_data = pd.concat([X_train, y_train], axis=1)
    train_data = pd.concat([train_data], axis=0, ignore_index=True)
    val_data = pd.concat([X_val, y_val], axis=1)
    val_data = pd.concat([val_data], axis=0, ignore_index=True)
    rl_data = pd.concat([X_rl, y_rl], axis=1)
    rl_data = pd.concat([rl_data], axis=0, ignore_index=True)

    return(features, train_data, val_data, rl_data, X_test, y_test)

def preprocess_with_feature_selection(train_dataset_paths, test_dataset_path, n_features=4):

    dataset, test_dataset = process_dataset(train_dataset_paths, test_dataset_path)

    data = pd.concat([dataset, test_dataset], axis=0)
    data = data.drop(columns=[col for col in ['version', 'Version'] if col in data])

    # scaling on both train and test to keep ratio
    scaler = MinMaxScaler()
    scaler.fit(data.select_dtypes(include=['float64', 'int64']).drop(
        columns=[col for col in ["bug"] if col in data.select_dtypes(include=['float64', 'int64']).columns]))


    X = scaler.transform(dataset[data.columns].select_dtypes(include=['float64', 'int64']).drop(columns=['bug']))
    X = pd.DataFrame(X, columns=dataset[data.columns].drop(columns=['bug']).select_dtypes(include=['float64', 'int64']).columns)

    y = dataset['bug']

    features = Feature_Selection(X, y)

    X_test = scaler.transform(test_dataset[data.columns].select_dtypes(include=['float64', 'int64']).drop(columns=['bug']))
    X_test = pd.DataFrame(X_test, columns=test_dataset[data.columns].drop(columns=['bug']).select_dtypes(include=['float64', 'int64']).columns)
    X_test = X_test[X.columns.to_list()].copy()  

    y_test = test_dataset['bug']

    X = X[features]
    X_test = X_test[features]

    X_train, X_val_rl, y_train, y_val_rl = train_test_split(X, y, test_size=0.5, random_state=42)
    X_val, X_rl, y_val, y_rl = train_test_split(X_val_rl, y_val_rl, test_size=0.7, random_state=42)

    X_train = X_train.loc[:, X_train.nunique() > 1]

    features = X_train.columns.to_list()
    X_val = X_val[features]
    X_rl = X_rl[features]
    X_test = X_test[features]

    X_train_resampled, y_train_resampled = resample(X_train, y_train)
    X_train, y_train = X_train_resampled.copy(), y_train_resampled.copy()

    train_data = pd.concat([X_train, y_train], axis=1)
    train_data = pd.concat([train_data], axis=0, ignore_index=True)
    val_data = pd.concat([X_val, y_val], axis=1)
    val_data = pd.concat([val_data], axis=0, ignore_index=True)
    rl_data = pd.concat([X_rl, y_rl], axis=1)
    rl_data = pd.concat([rl_data], axis=0, ignore_index=True)

    return(features, train_data, val_data, rl_data, X_test, y_test)



def preprocess(X_train, X_rl, X_test, y_train, y_rl, y_test):

    data = pd.concat([X_train, X_rl, X_test], axis=0)
    data = data.drop(columns=[col for col in ['version', 'Version'] if col in data.columns]).select_dtypes(
        include=['float64', 'int64'])

    # scaling on both train and test to keep ratio
    scaler = MinMaxScaler()
    scaler.fit(data)


    X = scaler.transform(X_train[data.columns].select_dtypes(include=['float64', 'int64']))
    X = pd.DataFrame(X, columns=data.columns)

    X_rl = scaler.transform(X_rl[data.columns].select_dtypes(include=['float64', 'int64']))
    X_rl = pd.DataFrame(X_rl, columns=data.columns)

    X_test = scaler.transform(X_test[data.columns].select_dtypes(include=['float64', 'int64']))
    X_test = pd.DataFrame(X_test, columns=data.columns)

    X_train, X_val, y_train, y_val = train_test_split(X, y_train, test_size=0.3, random_state=42)

    X_train = X_train.reset_index(drop=True)
    X_val = X_val.reset_index(drop=True)
    X_rl = X_rl.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_val = y_val.reset_index(drop=True)
    y_rl = y_rl.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)
    

    X_train = X_train.loc[:, X_train.nunique() > 1]

    features = X_train.columns.to_list()
    X_val = X_val[features]
    X_rl = X_rl[features]
    X_test = X_test[features]

    X_train_resampled, y_train_resampled = resample(X_train, y_train)
    X_train, y_train = X_train_resampled.copy(), y_train_resampled.copy()

    train_data = pd.concat([X_train, y_train], axis=1)
    train_data = pd.concat([train_data], axis=0, ignore_index=True)

    val_data = pd.concat([X_val, y_val], axis=1)
    val_data = pd.concat([val_data], axis=0, ignore_index=True)

    rl_data = pd.concat([X_rl, y_rl], axis=1)
    rl_data = pd.concat([rl_data], axis=0, ignore_index=True)

    test_data = pd.concat([X_test, y_test], axis=1)
    test_data = pd.concat([test_data], axis=0, ignore_index=True)

    print(f'features being used for train and predictions: {features}')

    return(train_data, val_data, rl_data, test_data)

from itertools import combinations

def process_and_build_models_on_differenet_fetures(train_data, val_data, score):
    
    X = train_data.drop(columns=['bug'])
    y = train_data['bug']
    X_val = val_data.drop(columns=['bug'])
    y_val = val_data['bug']
    trained_models = {}
    features_list = {}
    
    model_counter = 0  
    for r in range(2, len(X.columns) + 1):  
        for subset in combinations(X.columns.to_list(), r):
            selected_features = list(subset)
            X_train_subset = X[selected_features]
            X_val_subset = X_val[selected_features]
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
                        n_iter=1,
                        scoring='f1',   #Parameter
                        cv=3, 
                        verbose=0,
                        random_state=42,
                        n_jobs=-1,
                        error_score='raise'
                    )
                    
                    random_search.fit(X_train_subset, y)
                    best_model = random_search.best_estimator_
                    best_score = random_search.best_score_

                except Exception as e:
                    print(f"Error with {name}: {e}. Using default model.")
                    best_model = model.fit(X_train_subset, y)
                
                pred = best_model.predict(X_val_subset)
                f1 = f1_score(y_val, pred)
                acc = accuracy_score(y_val, pred)
                auc = roc_auc_score(y_val, pred)

                if acc > score :
                    trained_models[model_counter] = best_model  
                    features_list[model_counter] = selected_features 
                    model_counter += 1
                    print(f'model {name} was selected, accuracy={acc}, auc={auc} , f1={f1}')
                #else:
                    #print(f'model {name} was not selected, accuracy={acc}, f1={f1}')

    return trained_models, features_list


def model_filtering(val_data, trained_models, features_list):
    X = val_data.drop(columns=['bug'])
    y = val_data['bug']
    filtered_models = {}
    filtered_features = {}
    model_counter = 0
    new_trained_models = {}
    new_features_list = {}
    seen_models = []
    print(f'number of models: {len(trained_models)}')

    for index, row in X.iterrows():
        print(f'index={index}')
        score = 0
        row = pd.DataFrame(row.values.reshape(1, -1), columns=X.columns)
        filtered_models[index] = []
        filtered_features[index] = []
        for i in range(len(trained_models)):
            model = trained_models[i]
            features = features_list[i]
            pred = model.predict(row[features])
            if pred == y[index]:
                filtered_models[index].append(i)
                print(f'model{i} predicted index {index}')

    for index in range(len(X)):
        score = 0
        model_index = -1
        for i in filtered_models[index]:
            model = trained_models[i]
            features = features_list[i]
            preds = model.predict(X[features])
            new_score = f1_score(preds, y)
            if new_score > score:
                model_index = i
                score = new_score
        if model_index == -1 :
            print(f'no models for index {index}')
        else:
            print(f'model {model_index} selected for index {index}')
            if i not in np.unique(seen_models):
                seen_models.append(model_index)
    print(f'seen models: {seen_models}')

    for i in seen_models:   
        new_trained_models[model_counter] = trained_models[i]
        new_features_list[model_counter] = features_list[i]
        model_counter += 1

    print(f'new number of models: {len(new_trained_models)}')
    return new_trained_models, new_features_list


from stable_baselines3 import PPO



def set_random_seed(seed=42):
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class CustomMlpPolicy(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(CustomMlpPolicy, self).__init__()
        self.layer1 = nn.Linear(input_dim, 512)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(512, 256)
        self.layer3 = nn.Linear(256, output_dim)

    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        return self.layer3(x)

def ppo(num_bins, rl_data, trained_models, features, learn_rate=0.000699999):

    # تعریف محیط
    env = DataFrameEnv(rl_data, len(trained_models), trained_models, features, num_bins)

    policy_kwargs = dict(
    net_arch=[512, 256]  
)

    observation_limit = 5000  

    set_random_seed(42)

    rl_model = PPO('MlpPolicy', env, verbose=1, learning_rate=lambda f: 0.0001 + (0.001 - 0.0001) * f, ent_coef=0.1, clip_range=0.3)
    
    return env, rl_model


def ppo_learn(env, rl_model, total_timesteps):
    set_random_seed(42)
    rl_model.learn(total_timesteps=total_timesteps, reset_num_timesteps=False)
    seen_states = env.seen_states
    return rl_model, seen_states


def get_results(X_test, y_test, rl_model, seen_states, trained_models,features, num_bins):
    set_random_seed(42)
    env_test = DataFrameEnvTest(X_test, seen_states, len(trained_models), num_bins)

    seen_states = env_test.seen_states
    
    states = []
    for f, value in seen_states.items():
        states.append({
            'features': f,    
            'count': value['count'], 
            'code': value['code']   
        })

    states_df = pd.DataFrame(states)

    state, _ = env_test.reset() 
    predictions = []

    for _ in range(len(X_test)): 
        action, _states = rl_model.predict(state)  
        predictions.append(action)  
        state, reward, done, truncated, _ = env_test.step(action) 
        if done:
            state, _ = env_test.reset()  

    results = X_test.copy()
    results['bug'] = y_test
    results['model'] = predictions
    results['prediction'] = np.nan

    for i in range(len(trained_models)):
        X_model = results[results['model'] == i]
        X_model = X_model.drop(columns=['bug', 'model', 'prediction'])
        X_model = X_model[features[i]]
        
        if len(X_model) > 0:
            model = trained_models[i]
            preds = model.predict(X_model)
            results.loc[results['model'] == i, 'prediction'] = preds

    return results, states_df