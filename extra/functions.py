
from sklearn.feature_selection import mutual_info_classif
import numpy as np
import pandas as pd


def Feature_Selection(X, y):

    X = X.select_dtypes(include=['float64', 'int64'])

    mi = mutual_info_classif(X, y, random_state=42)

    mi_df = pd.DataFrame(mi, index=X.columns, columns=['MI'])
    mi_df = mi_df.sort_values(by='MI', ascending=False)

    important_features = mi_df[mi_df['MI'] > 0].index.tolist()  #Parameter

    return important_features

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


from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.cluster import KMeans
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.utils import shuffle
from imblearn.over_sampling import SMOTE


def Create_Subsets(train_data, n_subsets, random_state=42):
    subsets = []
    X_train = train_data.drop(columns=["bug"])
    y_train = train_data["bug"]

    # seed for numpy
    np.random.seed(random_state)

    for i in range(n_subsets):
        # bootstrap sampling
        indices = np.random.choice(X_train.index, size=len(X_train), replace=True)
        X_subset = X_train.loc[indices].reset_index(drop=True)
        y_subset = y_train.loc[indices].reset_index(drop=True)

        # resampling with random state
        X_resampled, y_resampled = resample(X_subset, y_subset, random_state=random_state)

        # DataFrame
        subset_resampled = pd.DataFrame(X_resampled)
        subset_resampled["bug"] = y_resampled

        # shuffling
        subset_resampled = shuffle(subset_resampled, random_state=random_state)

        subsets.append(subset_resampled)

    return subsets

def make_subsets_using_kmeans(df, n_subsets, random_state=42):
    bootstrapped_subsets = []
    X = df.drop(columns = ['bug'])

    # kmeans
    kmeans = KMeans(n_clusters=n_subsets, random_state=random_state)
    cluster_labels = kmeans.fit_predict(X)
    df['cluster'] = cluster_labels

    if len(df[df['bug'] == 1]) < len(df[df['bug'] == 0]):
        minority_class_data = df[df['bug'] == 1]
    else:
        minority_class_data = df[df['bug'] == 0]

    for cluster_id in range(n_subsets):
        print(f'Processing cluster: {cluster_id}')
        
        main_cluster_data = df[df['cluster'] == cluster_id]
        
        if len(np.unique(main_cluster_data['bug'])) == 1:
            # if there is only one class in cluster add samples from other class to the cluster
            sample_size = len(minority_class_data)
            sample = minority_class_data.sample(n=sample_size, replace=True, random_state=random_state)
            main_cluster_data = pd.concat([main_cluster_data, sample], axis=0)

        # sampling of datas
        sample = df.sample(n=int((len(df) - len(main_cluster_data)) * 0.8), replace=True, random_state=random_state)
        cluster_data = pd.concat([main_cluster_data, sample], axis=0)

        # resampling
        X_cluster, y_cluster = resample(cluster_data.drop(columns=['bug', 'cluster']), cluster_data['bug'], random_state=random_state)

        subset = X_cluster.copy()
        subset['bug'] = y_cluster

        # shuffling
        subset = shuffle(subset, random_state=random_state)

        bootstrapped_subsets.append(subset)

    return bootstrapped_subsets, kmeans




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

def build_model(X_train, y_train, i):
    name, model = list(models.items())[i]
    #print(f'Building model {name}')
    
    try:
        random_search = RandomizedSearchCV(
            estimator=model,
            param_distributions=params[name],
            n_iter=10,
            scoring='f1',   #Parameter
            cv=3, 
            verbose=1,
            random_state=42,
            n_jobs=-1,
            error_score='raise'
        )
        
        random_search.fit(X_train, y_train)
        best_model = random_search.best_estimator_
        best_score = random_search.best_score_

    except Exception as e:
        print(f"Error with {name}: {e}. Using default model.")
        best_model = model.fit(X_train, y_train)
    
    return name, best_model, best_score

def build_model_2(X_train, y_train, i):
    name, model = list(models.items())[i]
    #print(f'Building model {name}')
    print(f'columns trainning on : {X_train.columns.to_list()}')
    model.fit(X_train, y_train)
    
    return name, model

def build_model_all_models(X_train, y_train):
    models_with_params = [
    LogisticRegression(solver='liblinear', max_iter=10000, random_state=42, penalty='l1', C=0.01),
    LogisticRegression(solver='liblinear', max_iter=10000, random_state=42, penalty='l1', C=0.1),
    LogisticRegression(solver='liblinear', max_iter=10000, random_state=42, penalty='l1', C=1),
    LogisticRegression(solver='liblinear', max_iter=10000, random_state=42, penalty='l1', C=10),
    LogisticRegression(solver='liblinear', max_iter=10000, random_state=42, penalty='l1', C=100),
    LogisticRegression(solver='liblinear', max_iter=10000, random_state=42, penalty='l2', C=0.01),
    LogisticRegression(solver='liblinear', max_iter=10000, random_state=42, penalty='l2', C=0.1),
    LogisticRegression(solver='liblinear', max_iter=10000, random_state=42, penalty='l2', C=1),
    LogisticRegression(solver='liblinear', max_iter=10000, random_state=42, penalty='l2', C=10),
    LogisticRegression(solver='liblinear', max_iter=10000, random_state=42, penalty='l2', C=100),

    SVC(random_state=42, C=0.1, kernel='linear', gamma='scale'),
    SVC(random_state=42, C=0.1, kernel='linear', gamma='auto'),
    SVC(random_state=42, C=0.1, kernel='rbf', gamma='scale'),
    SVC(random_state=42, C=0.1, kernel='rbf', gamma='auto'),
    SVC(random_state=42, C=1, kernel='linear', gamma='scale'),
    SVC(random_state=42, C=1, kernel='linear', gamma='auto'),
    SVC(random_state=42, C=1, kernel='rbf', gamma='scale'),
    SVC(random_state=42, C=1, kernel='rbf', gamma='auto'),
    SVC(random_state=42, C=10, kernel='linear', gamma='scale'),
    SVC(random_state=42, C=10, kernel='linear', gamma='auto'),
    SVC(random_state=42, C=10, kernel='rbf', gamma='scale'),
    SVC(random_state=42, C=10, kernel='rbf', gamma='auto'),

    MLPClassifier(max_iter=100000, random_state=42, early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, hidden_layer_sizes=(4,), activation='relu', alpha=0.0001),
    MLPClassifier(max_iter=100000, random_state=42, early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, hidden_layer_sizes=(4,), activation='relu', alpha=0.001),
    MLPClassifier(max_iter=100000, random_state=42, early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, hidden_layer_sizes=(4,), activation='relu', alpha=0.01),
    MLPClassifier(max_iter=100000, random_state=42, early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, hidden_layer_sizes=(4,), activation='relu', alpha=0.1),
    MLPClassifier(max_iter=100000, random_state=42, early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, hidden_layer_sizes=(4,), activation='tanh', alpha=0.0001),
    MLPClassifier(max_iter=100000, random_state=42, early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, hidden_layer_sizes=(4,), activation='tanh', alpha=0.001),
    MLPClassifier(max_iter=100000, random_state=42, early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, hidden_layer_sizes=(4,), activation='tanh', alpha=0.01),
    MLPClassifier(max_iter=100000, random_state=42, early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, hidden_layer_sizes=(4,), activation='tanh', alpha=0.1),
    
    RandomForestClassifier(random_state=42, n_estimators=50, max_depth=None, min_samples_split=2),
    RandomForestClassifier(random_state=42, n_estimators=50, max_depth=None, min_samples_split=5),
    RandomForestClassifier(random_state=42, n_estimators=50, max_depth=5, min_samples_split=2),
    RandomForestClassifier(random_state=42, n_estimators=50, max_depth=5, min_samples_split=5),
    RandomForestClassifier(random_state=42, n_estimators=50, max_depth=10, min_samples_split=2),
    RandomForestClassifier(random_state=42, n_estimators=50, max_depth=10, min_samples_split=5),
    RandomForestClassifier(random_state=42, n_estimators=100, max_depth=None, min_samples_split=2),
    RandomForestClassifier(random_state=42, n_estimators=100, max_depth=None, min_samples_split=5),
    RandomForestClassifier(random_state=42, n_estimators=100, max_depth=5, min_samples_split=2),
    RandomForestClassifier(random_state=42, n_estimators=100, max_depth=5, min_samples_split=5),
    
    GradientBoostingClassifier(random_state=42, n_estimators=50, learning_rate=0.01, max_depth=3),
    GradientBoostingClassifier(random_state=42, n_estimators=50, learning_rate=0.01, max_depth=5),
    GradientBoostingClassifier(random_state=42, n_estimators=50, learning_rate=0.05, max_depth=3),
    GradientBoostingClassifier(random_state=42, n_estimators=50, learning_rate=0.05, max_depth=5),
    GradientBoostingClassifier(random_state=42, n_estimators=50, learning_rate=0.1, max_depth=3),
    GradientBoostingClassifier(random_state=42, n_estimators=50, learning_rate=0.1, max_depth=5),
    GradientBoostingClassifier(random_state=42, n_estimators=100, learning_rate=0.01, max_depth=3),
    GradientBoostingClassifier(random_state=42, n_estimators=100, learning_rate=0.01, max_depth=5),
    GradientBoostingClassifier(random_state=42, n_estimators=100, learning_rate=0.05, max_depth=3),
    GradientBoostingClassifier(random_state=42, n_estimators=100, learning_rate=0.05, max_depth=5),
    GradientBoostingClassifier(random_state=42, n_estimators=100, learning_rate=0.1, max_depth=3),
    GradientBoostingClassifier(random_state=42, n_estimators=100, learning_rate=0.1, max_depth=5),
    
    DecisionTreeClassifier(random_state=42, criterion='gini', max_depth=None, min_samples_split=2),
    DecisionTreeClassifier(random_state=42, criterion='gini', max_depth=None, min_samples_split=5),
    DecisionTreeClassifier(random_state=42, criterion='gini', max_depth=5, min_samples_split=2),
    DecisionTreeClassifier(random_state=42, criterion='gini', max_depth=5, min_samples_split=5),
    DecisionTreeClassifier(random_state=42, criterion='gini', max_depth=10, min_samples_split=2),
    DecisionTreeClassifier(random_state=42, criterion='gini', max_depth=10, min_samples_split=5),
    DecisionTreeClassifier(random_state=42, criterion='entropy', max_depth=None, min_samples_split=2),
    DecisionTreeClassifier(random_state=42, criterion='entropy', max_depth=None, min_samples_split=5),
    DecisionTreeClassifier(random_state=42, criterion='entropy', max_depth=5, min_samples_split=2),
    DecisionTreeClassifier(random_state=42, criterion='entropy', max_depth=5, min_samples_split=5),
    
    KNeighborsClassifier(n_jobs=-1, n_neighbors=3, weights='uniform', algorithm='auto'),
    KNeighborsClassifier(n_jobs=-1, n_neighbors=3, weights='uniform', algorithm='ball_tree'),
    KNeighborsClassifier(n_jobs=-1, n_neighbors=3, weights='uniform', algorithm='kd_tree'),
    KNeighborsClassifier(n_jobs=-1, n_neighbors=3, weights='uniform', algorithm='brute'),
    KNeighborsClassifier(n_jobs=-1, n_neighbors=3, weights='distance', algorithm='auto'),
    KNeighborsClassifier(n_jobs=-1, n_neighbors=3, weights='distance', algorithm='ball_tree'),
    KNeighborsClassifier(n_jobs=-1, n_neighbors=3, weights='distance', algorithm='kd_tree'),
    KNeighborsClassifier(n_jobs=-1, n_neighbors=3, weights='distance', algorithm='brute'),
    KNeighborsClassifier(n_jobs=-1, n_neighbors=5, weights='uniform', algorithm='auto'),
    KNeighborsClassifier(n_jobs=-1, n_neighbors=5, weights='uniform', algorithm='ball_tree')
    # و همینطور ادامه دهید برای بقیه مدل‌ها
]
    
    trained_models = []
    for i in range(len(models_with_params)):
        model = models_with_params[i]
        model.fit(X_train, y_train)
        trained_models.append(model)

    return trained_models


# %%
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd



def map_to_bin(value, bins):
    return int(value * (bins - 1))  


import numpy as np

class DataFrameEnv(gym.Env):
    def __init__(self, df, num_actions, trained_models, features, num_bins=100, random_state=42):
        super(DataFrameEnv, self).__init__()
        self.df = df
        self.X = self.df.drop(columns=['bug'])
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
        self.state_code = 0

    def reset(self, seed=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.state_code = 0
        return self._get_state(self.X.iloc[[self.current_step]]), {}

    def step(self, action):
        step = self.current_step
        self.current_step += 1

        if self.current_step >= len(self.X):
            done = True
            self.current_step = 0  
        else:
            done = False

        next_state = self._get_state(self.X.iloc[[self.current_step]])
        truncated = False

        model = self.trained_models[action]  
        row = self.X.iloc[[step]]
        print(f'action = {action}')

        selected_features = self.features[action]
        print(f'action = {action} ,features = {selected_features}')
        values = row[selected_features]
        pred = model.predict(values)  

        if pred == self.df.iloc[step]['bug']:
            reward = 1
        else:
            reward = -1

        print(f'y={self.df.iloc[step]['bug']}, pred={pred}, reward={reward}')
        return next_state, reward, done, truncated, {}

    def _get_state(self, row):
        state = []
        for feature in row.iloc[0]:
            state.append(map_to_bin(feature, self.num_bins))  # تبدیل به باینری

        if tuple(state) in self.seen_states:
            self.seen_states[tuple(state)]['count'] += 1
        else:
            self.seen_states[tuple(state)] = { 
            'count': 1,
            'code': self.state_code
        }
            self.state_code += 1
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
        self.state_code = 0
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
            self.seen_states[tuple(state)] = {
            'count': 1,
            'code': self.state_code
        }
            self.state_code -= 1
        
        return tuple(state)


import os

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

def preprocess(train_dataset_paths, test_dataset_path, n_features=4):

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
    X = X[features].copy() 


    X_test = scaler.transform(test_dataset[data.columns].select_dtypes(include=['float64', 'int64']).drop(columns=['bug']))
    X_test = pd.DataFrame(X_test, columns=test_dataset[data.columns].drop(columns=['bug']).select_dtypes(include=['float64', 'int64']).columns)
    X_test = X_test[features].copy()  

    y_test = test_dataset['bug']


    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.5, random_state=42)

    train_data = pd.concat([X_train, y_train], axis=1)
    val_data = pd.concat([X_val, y_val], axis=1)

    #X_val_resampled, y_val_resampled = resample(X_val, y_val)
    #X_val, y_val = X_val_resampled.copy(), y_val_resampled.copy()

    return(features, X_train, y_train, train_data, val_data, X_test, y_test)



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


    features = Feature_Selection(X, y)
    X = X[features].copy() 


    X_test = scaler.transform(test_dataset[data.columns].select_dtypes(include=['float64', 'int64']).drop(columns=['bug']))
    X_test = pd.DataFrame(X_test, columns=test_dataset[data.columns].drop(columns=['bug']).select_dtypes(include=['float64', 'int64']).columns)

    X_test = X_test[features].copy()  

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
 
    features = X.columns.to_list()


    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.5, random_state=42)

    X_val_resampled, y_val_resampled = resample(X_val, y_val)
    X_val, y_val = X_val_resampled.copy(), y_val_resampled.copy()

    train_data = pd.concat([X_train, y_train], axis=1)
    val_data = pd.concat([X_val, y_val], axis=1)

    

    return(features, X_train, y_train, train_data, val_data, X_test, y_test)

# %%
def process_and_build_models_for_clusters(train_data, n):

    #oversampled_subsets, kmeans = make_subsets_using_kmeans(train_data, n)
    oversampled_subsets = Create_Subsets(train_data, n)
    names = []
    trained_models = []
    for i in range(n):
      X_subset = oversampled_subsets[i].drop(columns=['bug'])
      y_subset = oversampled_subsets[i]['bug']

      name, trained_model, score = build_model(X_subset, y_subset, i)
      if score > 0.8:
        trained_models.append(trained_model)
        names.append(name)
      print('--------------------------------------')
    for i in range(len(names)):
        print(f'model {names[i]} selected as model {i}')
    print('--------------------------------------')
    
    return(trained_models)

def process_and_build_models_for_clusters_2(train_data, n):

    oversampled_subsets, kmeans = make_subsets_using_kmeans(train_data, n)
    #oversampled_subsets = Create_Subsets(train_data, n)
    names = []
    trained_models = []
    for i in range(n):
      X_subset = oversampled_subsets[i].drop(columns=['bug'])
      y_subset = oversampled_subsets[i]['bug']

      for j in range(len(models)):
        name, trained_model, score = build_model(X_subset, y_subset, j)
        if score > 0.5:
            trained_models.append(trained_model)
            names.append(name)
      print('--------------------------------------')
    for i in range(len(names)):
        print(f'model {names[i]} selected as model {i}')
    print('--------------------------------------')
    
    return(trained_models)

def process_and_build_all_models(train_data, n):

    oversampled_subsets, kmeans = make_subsets_using_kmeans(train_data, n)
    #oversampled_subsets = Create_Subsets(train_data, n)
    names = []
    trained_models = []
    for i in range(n):
      X_subset = oversampled_subsets[i].drop(columns=['bug'])
      y_subset = oversampled_subsets[i]['bug']

      trained_models_for_subset = build_model_all_models(X_subset, y_subset)
      for model in trained_models_for_subset:
          trained_models.append(model)
    print('--------------------------------------')
    
    return(trained_models)

from itertools import combinations

def process_and_build_models_on_differenet_fetures(train_data):
    X = train_data.drop(columns=['bug'])
    y = train_data['bug']
    trained_models = {}
    features_list = {}
    r_in = 2
    i = r_in
    for r in range(r_in, len(X.columns)+1):  # از زیرمجموعه‌های تک ویژگی تا همه ویژگی‌ها
        for subset in combinations(X.columns, r):
            selected_features = list(subset)
            X_train_subset = X[selected_features]
            print(f'fit on columns = {selected_features}')
            
            for j in range(len(models)):
                print(f'i  = {i},model and features for {[(i - r_in) * len(models) + j]}')
                name, trained_model = build_model_2(X_train_subset, y, j)
                trained_models[(i - r_in) * len(models) + j] = trained_model
                features_list[(i - r_in) * len(models) + j] = selected_features
            i += 1

    return trained_models, features_list

# %%

from stable_baselines3.common.callbacks import BaseCallback

class StopTrainingOnRewardThresholdCallback(BaseCallback):
    def __init__(self, reward_threshold, check_freq=1000, verbose=1):
        super(StopTrainingOnRewardThresholdCallback, self).__init__()
        self.reward_threshold = reward_threshold
        self.check_freq = check_freq
        self.verbose = verbose

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            ep_rew_mean = self.model.ep_info_buffer[-1]['r']  # آخرین پاداش از ep_info_buffer
            if ep_rew_mean >= self.reward_threshold:
                if self.verbose > 0:
                    print(f"Stopping training as the reward mean {ep_rew_mean} reached the threshold.")
                return False  # متوقف کردن یادگیری
        return True


class AdjustTrainingOnLowRewardCallback(BaseCallback):
    def __init__(self, reward_threshold, additional_timesteps=1000, check_freq=1000, verbose=1):
        super(AdjustTrainingOnLowRewardCallback, self).__init__()
        self.reward_threshold = reward_threshold
        self.additional_timesteps = additional_timesteps
        self.check_freq = check_freq
        self.verbose = verbose

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            ep_rew_mean = self.model.ep_info_buffer[-1]['r']  # آخرین پاداش از ep_info_buffer

            if ep_rew_mean < self.reward_threshold:
                if self.verbose > 0:
                    print(f"Reward is low: {ep_rew_mean}. Continuing training for more timesteps.")
                # در صورتی که پاداش کم باشد، مراحل اضافی به یادگیری اضافه می‌کنیم
                self.model.learn(total_timesteps=self.additional_timesteps, reset_num_timesteps=False)  # ادامه دادن یادگیری
        return True
    
class StopTrainingOnObservationLimitCallback(BaseCallback):
    def __init__(self, observation_limit, verbose=1):
        super(StopTrainingOnObservationLimitCallback, self).__init__()
        self.observation_limit = observation_limit
        self.verbose = verbose

    def _on_step(self) -> bool:

        num_observations = self.model.num_timesteps  

        if num_observations >= self.observation_limit:
            if self.verbose > 0:
                print(f"Stopping training as the number of observations ({num_observations}) reached the limit ({self.observation_limit}).")
            return False  

        return True


# %%
from stable_baselines3 import PPO



def set_random_seed(seed=42):
    np.random.seed(seed)
    # تنظیم رندم استیت برای PyTorch
    import torch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def ppo(num_bins, val_data, X_test, y_test, trained_models, features, learn_rate=0.000699999):
    # داده‌های ارزیابی
    X_val = val_data.drop(columns=['bug'])

    # تعریف محیط
    env = DataFrameEnv(val_data, len(trained_models), trained_models, features, num_bins)

    observation_limit = 5000  # تعداد مشاهدات که بعد از آن یادگیری متوقف می‌شود
    
    # تنظیم رندم استیت
    set_random_seed(42)

    # مدل PPO بدون استفاده از random_state
    rl_model = PPO('MlpPolicy', env, batch_size=100, n_steps=observation_limit, 
                   verbose=1, learning_rate=learn_rate)

    # Callback‌ها برای کنترل شرایط مختلف
    callback1 = StopTrainingOnRewardThresholdCallback(reward_threshold=len(val_data), check_freq=1000)
    callback2 = AdjustTrainingOnLowRewardCallback(reward_threshold=0.7*len(val_data), additional_timesteps=1000, check_freq=1000)
    callback3 = StopTrainingOnObservationLimitCallback(observation_limit=observation_limit)

    callbacks = [callback1, callback2, callback3]
    
    # آموزش مدل
    rl_model.learn(total_timesteps=1000, reset_num_timesteps=False)

    seen_states = env.seen_states

    # محیط تست
    env_test = DataFrameEnvTest(X_test, seen_states, len(trained_models), num_bins)

    seen_states = env_test.seen_states
    
    states = []
    for f, value in seen_states.items():
        states.append({
            'features': f,    # ستون اول: کل تاپل
            'count': value['count'],  # ستون دوم: تعداد نمونه
            'code': value['code']    # ستون سوم: کد کلاس
        })

    states_df = pd.DataFrame(states)
    print('states in envs:')
    print(states_df)

    state, _ = env_test.reset() 
    predictions = []

    for _ in range(len(X_test)): 
        action, _states = rl_model.predict(state)  # پیش‌بینی اقدام
        predictions.append(action)  
        state, reward, done, truncated, _ = env_test.step(action)  # اجرای اقدام در محیط
        if done:
            state, _ = env_test.reset()  # بازنشانی محیط در صورت پایان اپیزود

    # ترکیب نتایج
    results = X_test.copy()
    results['bug'] = y_test
    results['model'] = predictions
    results['prediction'] = np.nan

    # انجام پیش‌بینی با مدل‌های مختلف
    for i in range(len(trained_models)):
        X_model = results[results['model'] == i]
        X_model = X_model.drop(columns=['bug', 'model', 'prediction'])
        X_model = X_model[features[i]]
        
        if len(X_model) > 0:
            model = trained_models[i]
            preds = model.predict(X_model)
            results.loc[results['model'] == i, 'prediction'] = preds

    return rl_model, results, states_df