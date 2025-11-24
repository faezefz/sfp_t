# %%
from sklearn.feature_selection import mutual_info_classif
import numpy as np
import pandas as pd


def Feature_Selection(X, y):
  X = X.select_dtypes(
      include=['float64', 'int64']).drop(
          columns=[col for col in ["version"] if col in X.select_dtypes(
      include=['float64', 'int64']).columns])

  mi = mutual_info_classif(X, y)

  mi_df = pd.DataFrame(mi, index=X.columns, columns=['MI'])
  mi_df = mi_df.sort_values(by='MI', ascending=False)

  important_features = mi_df[mi_df['MI'] > 0.01].index.tolist()

  return important_features

# %%
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler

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

def reduce_dimensions_with_autoencoder(df, encoding_dim=4, epochs=50, batch_size=256):

    scaler = StandardScaler()
    df_scaled = scaler.fit_transform(df)

    df_scaled_np = np.array(df_scaled)

    df_tensor = torch.tensor(df_scaled_np, dtype=torch.float32)

    input_dim = df_tensor.shape[1]  
    
    autoencoder = Autoencoder(input_dim, encoding_dim)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(autoencoder.parameters(), lr=0.001)

    for epoch in range(epochs):

        output = autoencoder(df_tensor)
        loss = criterion(output, df_tensor)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # استخراج ویژگی‌های فشرده‌شده
    with torch.no_grad():
        encoded_data = autoencoder.encoder(df_tensor)

    df_encoded = pd.DataFrame(encoded_data.numpy(), columns=[f'feature_{i+1}' for i in range(encoding_dim)])
    
    return df_encoded


# %%
from imblearn.over_sampling import SMOTE, RandomOverSampler

def resample(X, y):

    unique, counts = np.unique(y, return_counts=True)
    minority_count = min(counts)
    n_neighbors = min(5, minority_count - 1)  

    if n_neighbors < 1:
        n_neighbors = 1  

    # if low number of samples in the minority class
    if minority_count <= n_neighbors:
        print(f"Using RandomOverSampler due to low number of samples in the minority class.")
        ros = RandomOverSampler(random_state=42)
        X_resampled, y_resampled = ros.fit_resample(X, y)
    else:

        smote = SMOTE(k_neighbors=n_neighbors, random_state=42)
        X_resampled, y_resampled = smote.fit_resample(X, y)
    
    return X_resampled, y_resampled

# %%
from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.cluster import KMeans
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.utils import shuffle
from imblearn.over_sampling import SMOTE


def Create_Subsets(train_data, n_subsets):
  subsets =[]
  X_train = train_data.drop(columns=["bug"])
  y_train = train_data["bug"]

  for i in range(n_subsets):
        
    indices = np.random.choice(X_train.index, size=len(X_train), replace=True)
    X_subset = X_train.loc[indices].reset_index(drop=True)
    y_subset = y_train.loc[indices].reset_index(drop=True)

    X_resampled, y_resampled = resample(X_subset, y_subset)

    subset_resampled = pd.DataFrame(X_resampled)
    subset_resampled["bug"] = y_resampled

    subset_resampled = shuffle(subset_resampled)

    subsets.append(subset_resampled)


  return subsets

def make_subsets_using_kmeans(df, n_subsets):
    bootstrapped_subsets = []
    X = df.drop(columns = ['bug'])

    kmeans = KMeans(n_clusters=n_subsets, random_state=42)
    cluster_labels = kmeans.fit_predict(X)
    df['cluster'] = cluster_labels

    if len(df[df['bug'] == 1]) < len(df[df['bug'] == 0]):
        minority_class_data = df[df['bug'] == 1]
    else:
        minority_class_data = df[df['bug'] == 0]

    cluster_results = defaultdict(dict)

    for cluster_id in range(n_subsets):
        print(f'Processing cluster: {cluster_id}')
        
        main_cluster_data = df[df['cluster'] == cluster_id]
        
        if len(np.unique(main_cluster_data['bug'])) == 1:
            sample_size = len(minority_class_data)
            sample = minority_class_data.sample(n=sample_size, replace=True, random_state=42)
            main_cluster_data = pd.concat([main_cluster_data, sample], axis=0)

        sample = df.sample(n=int((len(df) - len(main_cluster_data)) * 0.2), replace=True, random_state=42)
        cluster_data = pd.concat([main_cluster_data, sample], axis=0)

        X_cluster, y_cluster = resample(cluster_data.drop(columns=['bug', 'cluster']), cluster_data['bug'])

        subset = X_cluster.copy()
        subset['bug'] = y_cluster

        bootstrapped_subsets.append(subset)

    return bootstrapped_subsets, kmeans


# %%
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


models = {
    'LogisticRegression': LogisticRegression(solver='liblinear', max_iter=10000, random_state=42),
    'SVC': SVC(random_state=42),
    'MLPClassifier': MLPClassifier(max_iter=100000, random_state=42),
    'RandomForestClassifier': RandomForestClassifier(random_state=42),
    'GradientBoostingClassifier': GradientBoostingClassifier(random_state=42),
    'DecisionTreeClassifier': DecisionTreeClassifier(random_state=42),
    'KNeighborsClassifier': KNeighborsClassifier()#,
    #'GaussianNB': GaussianNB()#,
    #'AdaBoostClassifier': AdaBoostClassifier(random_state=42),
    #'BaggingClassifier': BaggingClassifier(random_state=42),
    #'LDA': LDA(),
    #'RidgeClassifier': RidgeClassifier(random_state=42)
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
    }
    ,
    'DecisionTreeClassifier': {
        'criterion': ['gini', 'entropy'],
        'max_depth': [None, 5, 10],
        'min_samples_split': [2, 5]
    }
}

# %%
def build_model(X_train, y_train, i):
    name, model = list(models.items())[i]
    print(f'building model {name}')
    try:
        random_search = RandomizedSearchCV(
            estimator=model,
            param_distributions=params[name],
            n_iter=10,              
            scoring='roc_auc',
            cv=3,
            verbose=1,
            random_state=42,
            n_jobs=-1,
            error_score='raise'  
        )
        random_search.fit(X_train, y_train)
        best_model = random_search.best_estimator_

    except Exception as e:
        print(f"Error with {name}: {e}. Using default model.")
        best_model = model.fit(X_train, y_train)  

    return name, best_model

# %%
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd



def map_to_bin(value, bins):
    return int(value * (bins - 1))  #  تبدیل به بازه 0 تا 99

# ساخت محیط سفارشی
class DataFrameEnv(gym.Env):
    def __init__(self, df, num_actions, trained_models, num_bins=100):
        super(DataFrameEnv, self).__init__()
        self.df = df
        self.X = self.df.drop(columns=['bug'])
        self.current_step = 0
        self.num_bins = num_bins
        self.trained_models = trained_models

        self.action_space = spaces.Discrete(num_actions)  
        self.observation_space = spaces.Box(low=0, high=num_bins-1, shape=(len(self.X.columns),), dtype=np.int32)  

    def reset(self, seed=None):
        super().reset(seed=seed)
        self.current_step = 0

        return self._get_state(self.X.iloc[[self.current_step]]), {}

    def step(self, action):
        step = self.current_step
        self.current_step += 1
        if self.current_step >= len(self.X):
            done = True
            self.current_step = 0  # Reset to the first step after the episode ends
        else:
            done = False

        next_state = self._get_state(self.X.iloc[[self.current_step]])
        truncated = False

        model = self.trained_models[action]
        row = self.X.iloc[[step]]
        pred = model.predict(row)

        if pred == self.df.iloc[step]['bug']:
          reward = 1
        else:
          reward = 0

        return next_state, reward, done, truncated, {}

    def _get_state(self, row):
        state = []
        for feature in row.iloc[0]:
            state.append(map_to_bin(feature, self.num_bins))
        return tuple(state)

    def render(self):
        print(f"Step: {self.current_step}")




# %%

class DataFrameEnvTest(gym.Env):
    def __init__(self, df, num_actions, num_bins=100):
        super(DataFrameEnvTest, self).__init__()
        self.df = df
        self.current_step = 0
        self.num_bins = num_bins

        self.action_space = spaces.Discrete(num_actions)  

        self.observation_space = spaces.Box(low=0, high=num_bins-1, shape=(len(self.df.columns),), dtype=np.int32)  
        print(self.observation_space)

    def reset(self, seed=None):
        super().reset(seed=seed)
        self.current_step = 0
        return self._get_state(self.df.iloc[[self.current_step]]), {}

    def step(self, action):
        step = self.current_step
        self.current_step += 1
        if self.current_step >= len(self.df):
            done = True
            self.current_step = 0  # Reset to the first step after the episode ends
        else:
            done = False
        next_state = self._get_state(self.df.iloc[[self.current_step]])
        truncated = False
        return next_state, 0, done, truncated, {}

    def _get_state(self, row):
        state = []
        for feature in row.iloc[0]:
            state.append(map_to_bin(feature, self.num_bins))
        return tuple(state)



# %%
def process_dataset(dataset_paths, test_dataset_path):
    #takes all datasets for training and combines them
    
    dfs = [pd.read_csv(path) for path in dataset_paths]
    dataset = pd.concat(dfs, axis=0, ignore_index=True)

    test_dataset = pd.read_csv(test_dataset_path)

    return dataset, test_dataset

# %%
from sklearn.preprocessing import MinMaxScaler

def preprocess(train_dataset_paths, test_dataset_path, n_features=4):

    dataset, test_dataset = process_dataset(train_dataset_paths, test_dataset_path)

    data = pd.concat([dataset, test_dataset], axis=0)

    # اعمال مقیاس‌بندی بر روی ویژگی‌های عددی
    scaler = MinMaxScaler()
    scaler.fit(data.select_dtypes(include=['float64', 'int64']).drop(
        columns=[col for col in ["bug"] if col in data.select_dtypes(include=['float64', 'int64']).columns]))

    # مقیاس‌بندی داده‌های آموزشی
    X = scaler.transform(dataset.select_dtypes(include=['float64', 'int64']).drop(columns=['bug']))
    X = pd.DataFrame(X, columns=dataset.drop(columns=['bug']).select_dtypes(include=['float64', 'int64']).columns)

    # اضافه کردن ستون 'bug' به X برای آموزش
    y = dataset['bug']

    # انتخاب ویژگی‌ها
    features = Feature_Selection(X, y)
    X = X[features].copy()  # انتخاب ویژگی‌ها بر اساس نام ستون‌ها

    # مقیاس‌بندی داده‌های تست
    X_test = scaler.transform(test_dataset.select_dtypes(include=['float64', 'int64']).drop(columns=['bug']))
    X_test = pd.DataFrame(X_test, columns=test_dataset.drop(columns=['bug']).select_dtypes(include=['float64', 'int64']).columns)

    # انتخاب ویژگی‌ها برای داده‌های تست
    X_test = X_test[features].copy()  # انتخاب ویژگی‌ها برای داده‌های تست

    # اضافه کردن ستون 'bug' به X_test برای تست
    y_test = test_dataset['bug']



    #X = reduce_dimensions_with_autoencoder(X, encoding_dim=n_features)
 
    #X_test = reduce_dimensions_with_autoencoder(X_test, encoding_dim=n_features)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.7, random_state=42)

    train_data = pd.concat([X_train, y_train], axis=1)
    val_data = pd.concat([X_val, y_val], axis=1)

    X_val_resampled, y_val_resampled = resample(X_val, y_val)
    X_val, y_val = X_val_resampled.copy(), y_val_resampled.copy()

    return(features, X_train, X_val, y_train, y_val, train_data, val_data, X_test, y_test)

# %%
def process_and_build_models_for_clusters(train_data, n):

    #oversampled_subsets, kmeans = make_subsets_using_kmeans(train_data, n)
    oversampled_subsets = Create_Subsets(train_data, n)

    trained_models = []
    for i in range(n):
      X_subset = oversampled_subsets[i].drop(columns=['bug'])
      y_subset = oversampled_subsets[i]['bug']

      name, trained_model = build_model(X_subset, y_subset, i)
      trained_models.append(trained_model)

    return(trained_models)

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
        # بررسی تعداد مشاهدات در هر مرحله
        num_observations = self.model.num_timesteps  

        if num_observations >= self.observation_limit:
            if self.verbose > 0:
                print(f"Stopping training as the number of observations ({num_observations}) reached the limit ({self.observation_limit}).")
            return False  # متوقف کردن یادگیری اگر تعداد مشاهدات به حد مورد نظر رسید

        return True


# %%
from stable_baselines3 import PPO



def ppo(num_bins, val_data, X_test, y_test, trained_models, learn_rate=0.000699999):


    X_val = val_data.drop(columns=['bug'])


    env = DataFrameEnv(val_data, len(trained_models), trained_models, num_bins)

    observation_limit = 50000  # تعداد مشاهدات که بعد از آن یادگیری متوقف می‌شود
    
    rl_model = PPO('MlpPolicy', env,batch_size=100, n_steps=observation_limit, verbose=1, learning_rate=learn_rate)

    

    callback1 = StopTrainingOnRewardThresholdCallback(reward_threshold=len(val_data), check_freq=1000)
    callback2 = AdjustTrainingOnLowRewardCallback(reward_threshold=0.9*len(val_data), additional_timesteps=1000, check_freq=1000)
    callback3 = StopTrainingOnObservationLimitCallback(observation_limit=observation_limit)

    callbacks = [callback1, callback2, callback3]
    rl_model.learn(total_timesteps=10000, reset_num_timesteps=True)




    # Test Env
    env_test = DataFrameEnvTest(X_test, len(trained_models), num_bins)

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
        if len(X_model) > 0 :
          model = trained_models[i]
          preds = model.predict(X_model)

          results.loc[results['model'] == i, 'prediction'] = preds

    


    return(rl_model, results)

from sklearn.metrics import accuracy_score, mean_squared_error, precision_score, recall_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
import os
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import MinMaxScaler


datasets = [
    '/content/drive/MyDrive/thesis phase1/Datasets/Camel/camel-1.0.csv',
    '/content/drive/MyDrive/thesis phase1/Datasets/Camel/camel-1.2.csv',
    '/content/drive/MyDrive/thesis phase1/Datasets/Camel/camel-1.4.csv',
    '/content/drive/MyDrive/thesis phase1/Datasets/Camel/camel-1.6.csv',
    '/content/drive/MyDrive/thesis phase1/Datasets/Jedit/jedit-4.3.csv'
]

train_dataset_paths = [
    'Datasets/Camel/camel-1.0.csv']
test_dataset_path = 'Datasets/Camel/camel-1.2.csv'

features, X_train, X_val, y_train, y_val, train_data, val_data, X_test, y_test = preprocess(train_dataset_paths, test_dataset_path, n_features=10)

trained_models = process_and_build_models_for_clusters(train_data, len(models))




# %%
#Testing learnig rates

num_bins = 10000
for learn_rate in np.arange(0.0003, 0.0008, 0.00001):
    print(f'learning_rate = {learn_rate}')

    rl_model, results = ppo(num_bins, val_data, X_test, y_test, trained_models, learn_rate)


    preds = results['prediction']

    acc = accuracy_score(y_test, preds)
    print(f"predictions Accuracy: {acc}%")

    precision = precision_score(y_test, preds)
    print(f"Precision: {precision}")

    recall = recall_score(y_test, preds)
    print(f"Recall: {recall}")

    auc = roc_auc_score(y_test, preds)
    print(f"AUC: {auc}")

    print('------------------------------------------')


# %%
num_bins = 10000
rl_model, results = ppo(num_bins, val_data, X_test, y_test, trained_models)


preds = results['prediction']

acc = accuracy_score(y_test, preds)
print(f"predictions Accuracy: {acc}%")

precision = precision_score(y_test, preds)
print(f"Precision: {precision}")

recall = recall_score(y_test, preds)
print(f"Recall: {recall}")

auc = roc_auc_score(y_test, preds)
print(f"AUC: {auc}")

# %% [markdown]
# train on 1.0 , 1.2 test 0n 1.4

# %%


train_dataset_paths = [
    'Datasets/Camel/camel-1.0.csv',
    'Datasets/Camel/camel-1.2.csv']
test_dataset_path = 'Datasets/Camel/camel-1.4.csv'

features, X_train, X_val, y_train, y_val, train_data, val_data, X_test, y_test = preprocess(train_dataset_paths, test_dataset_path, n_features=5)

trained_models = process_and_build_models_for_clusters(train_data, len(models))


rl_model, results = ppo(num_bins, val_data, X_test, y_test, trained_models)


preds = results['prediction']

acc = accuracy_score(y_test, preds)
print(f"predictions Accuracy: {acc}%")

precision = precision_score(y_test, preds)
print(f"Precision: {precision}")

recall = recall_score(y_test, preds)
print(f"Recall: {recall}")

auc = roc_auc_score(y_test, preds)
print(f"AUC: {auc}")



# %%
print(results)

# %%
for i in range(len(models)):
    print(f'model = {i}')

    res = results[results['model'] == i]

    if len(res) > 0:

        acc = accuracy_score(res['bug'], res['prediction'])
        print(f"predictions Accuracy: {acc}%")

        auc = roc_auc_score(res['bug'], res['prediction'])
        print(f"AUC: {auc}")

    print('---------------------------------------')


# %%
print(results[results['prediction']==1])


