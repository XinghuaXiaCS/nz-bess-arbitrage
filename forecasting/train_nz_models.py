# data + TFT + DSAC train
# Box-Cox datadim

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from scipy import stats
import os
import warnings
import random
from collections import deque
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# Set data paths
DATA_FOLDER = r"F:\MPS in Data Science\Data Science_Research Project_DATACSI 791\Energy Arbitrage\data"


class NZElectricityPreprocessor:
 """data - """

    def __init__(self):
        self.scalers = {}
        self.transformation_params = {}

    def box_cox_transform(self, data, lmbda=None):
 """Box-Cox - """
        # Ensure data is one-dimensional
        if isinstance(data, pd.Series):
            data = data.values
        if data.ndim > 1:
            data = data.flatten()

        # Ensure data is positive
        data_positive = np.maximum(data, 1e-8)

        if lmbda is None:
            transformed_data, lmbda = stats.boxcox(data_positive)
        else:
            if lmbda == 0:
                transformed_data = np.log(data_positive)
            else:
                transformed_data = (np.power(data_positive, lmbda) - 1) / lmbda
        return transformed_data, lmbda

    def determine_transformation_method(self, column_name):
 """method"""
        column_lower = column_name.lower()

        if 'price' in column_lower:
            return 'box_cox_minmax'
        elif any(fuel in column_lower for fuel in ['coal', 'diesel']) and 'generation' in column_lower:
            return 'yeo_johnson_minmax'
        elif any(reserve in column_lower for reserve in ['fir_price', 'sir_price', 'reserve']):
            return 'yeo_johnson_minmax'
        elif 'forward' in column_lower:
            return 'box_cox_minmax'
        else:
            return 'minmax'

    def preprocess_data(self, df):
 """data - """
        processed_data = {}

 print(f"start {df.shape[1]} colsdata...")

        for column in df.columns:
            try:
 # datamissingvalue
                if isinstance(df[column], pd.Series):
                    data = df[column].values
                else:
                    data = np.array(df[column])

                # Ensure data is one-dimensional
                if data.ndim > 1:
                    data = data.flatten()

 # missingvalue
                if np.isnan(data).any():
                    data = np.nan_to_num(data, nan=np.nanmean(data[~np.isnan(data)]) if not np.isnan(data).all() else 0)

                method = self.determine_transformation_method(column)

                if method == 'box_cox_minmax':
                    # Ensure data is positive
                    data = np.maximum(data, 1e-8)
                    transformed_data, lmbda = self.box_cox_transform(data)
                    scaler = MinMaxScaler()
                    scaled_data = scaler.fit_transform(transformed_data.reshape(-1, 1)).flatten()
                    self.transformation_params[column] = {'method': 'box_cox', 'lambda': lmbda}

                else:  # 'minmax'
                    scaler = MinMaxScaler()
                    scaled_data = scaler.fit_transform(data.reshape(-1, 1)).flatten()
                    self.transformation_params[column] = {'method': 'minmax_only'}

                processed_data[column] = scaled_data
                self.scalers[column] = scaler

            except Exception as e:
 print(f" cols {column} failed: {e}method")
 # MinMaxstandardize
                try:
                    data = np.array(df[column])
                    if data.ndim > 1:
                        data = data.flatten()
                    data = np.nan_to_num(data, nan=0)

                    scaler = MinMaxScaler()
                    scaled_data = scaler.fit_transform(data.reshape(-1, 1)).flatten()
                    processed_data[column] = scaled_data
                    self.scalers[column] = scaler
                    self.transformation_params[column] = {'method': 'minmax_fallback'}
                except Exception as e2:
 print(f" cols {column} failed: {e2}this cols")
                    continue

 print(f"ok {len(processed_data)} cols")
        return pd.DataFrame(processed_data, index=df.index)


class NZDataAdapter:
 """data - """

    def __init__(self, data_folder):
        self.data_folder = data_folder
        self.preprocessor = NZElectricityPreprocessor()
        self.scalers = {}

    def load_nz_data(self):
 """loaddata"""
        final_file = os.path.join(self.data_folder, 'fixed_electricity_dataset.csv')

        if os.path.exists(final_file):
 print(f"loaddata: {final_file}")
            df = pd.read_csv(final_file, index_col=0, parse_dates=True)
 print(f"dataloadok: {df.shape}")
            print(f"Time range: {df.index.min()} to {df.index.max()}")
            return df
        else:
 print(f"todatafile: {final_file}")
            return None

    def extract_price_data(self, df, region='UNI'):
 """ pricedata - """
 # price colsduplicate cols
        price_cols = [col for col in df.columns if f'Price_{region}' in col]

        if not price_cols:
            available_regions = list(
                set([col.split('_')[1].split('.')[0] for col in df.columns if col.startswith('Price_')]))
 print(f"to {region}can: {available_regions}")
            if available_regions:
                region = available_regions[0]
                price_cols = [col for col in df.columns if f'Price_{region}' in col]
 print(f": {region}")
            else:
 raise ValueError("topricedata")

 # price cols
        price_col = price_cols[0]
 print(f"price cols: {price_col}")

        price_data = df[[price_col]].copy()
        price_data = price_data.rename(columns={price_col: 'Price_CNI'})
        price_data['timestamp'] = price_data.index

        return price_data, region

    def create_tft_features(self, df, target_region='UNI'):
 """asTFTmodelfeature - """
 print("asTFTmodelfeature...")

        price_data, region = self.extract_price_data(df, target_region)

 # feature cols 
        feature_cols = []

 # 1. itspriceduplicate cols
        unique_price_regions = list(
            set([col.split('_')[1].split('.')[0] for col in df.columns if col.startswith('Price_')]))
        for price_region in unique_price_regions:
            if price_region != region:
 # tothis price cols
                region_cols = [col for col in df.columns if f'Price_{price_region}' in col]
                if region_cols:
                    feature_cols.append(region_cols[0])

 # pricefeaturecount
        feature_cols = feature_cols[:5]

 # 2. valuefeatureprice cols
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        non_price_cols = [col for col in numeric_cols if not col.startswith('Price_')]

 # valuefeature
        if len(non_price_cols) > 10:
            selected_features = random.sample(non_price_cols, 10)
            feature_cols.extend(selected_features)
        else:
            feature_cols.extend(non_price_cols)

 # colsin
        feature_cols = list(set(feature_cols))
        feature_cols = [col for col in feature_cols if col in df.columns]

 print(f" {len(feature_cols)} feature cols")
 print(f"feature cols: {feature_cols[:5]}")

 # featuredata
        try:
            combined_data = pd.concat([price_data[['Price_CNI']], df[feature_cols]], axis=1)
            combined_data['timestamp'] = combined_data.index

            # Check data quality
 print(f"mergedata: {combined_data.shape}")
 print(f"missingvaluecount: {combined_data.isnull().sum().sum()}")

            return combined_data

        except Exception as e:
 print(f"featurefailed: {e}")
 # failed
            simple_data = price_data.copy()
            simple_data['timestamp'] = simple_data.index
            return simple_data

    def preprocess_for_tft(self, df):
 """data Box-Cox inputasandindex"""
 print("Kapoor & Wichitaksornmethoddata...")

        target_col = 'Price_CNI'
 # notin Price_CNIhasits Price_* Price_CNI
        if target_col not in df.columns:
            candidates = [c for c in df.columns if c.startswith('Price_')]
            if not candidates:
 raise ValueError("toprice colsPrice_*")
 print(f"Found {target_col} {candidates[0]} ")
            df = df.copy()
            df[target_col] = df[candidates[0]]

 # has timestamp colshasindex
        if 'timestamp' not in df.columns:
            idx_ts = pd.to_datetime(df.index, errors='coerce')
            if idx_ts.isna().all():
 raise ValueError("has 'timestamp' colsindexnotisindex")
            df = df.copy()
            df['timestamp'] = idx_ts

        price_series = df[target_col]
        feature_data = df.drop([target_col, 'timestamp'], axis=1, errors='ignore')

 print(f"pricedata: {price_series.shape}")
 print(f"featuredata: {feature_data.shape}")

 # ---- 1) featurealreadyhas ----
        if feature_data.shape[1] > 0:
            processed_features = self.preprocessor.preprocess_data(feature_data)
        else:
            processed_features = pd.DataFrame(index=df.index)

 # ---- 2) pricemissing + value + Box-Cox/Log + MinMax ----
 # as numpyand df rows
        price_values = pd.to_numeric(price_series, errors='coerce').to_numpy().astype(float).ravel()
        if price_values.shape[0] != len(df):
 raise ValueError(f"pricenotprice_values={price_values.shape[0]} vs df={len(df)}")

 # missingvalue
        if np.isnan(price_values).all():
 raise ValueError("price colsas NaN")
        nan_fill = np.nanmedian(price_values[~np.isnan(price_values)])
        price_values = np.nan_to_num(price_values, nan=nan_fill)

 # valueBox-Cox >0
        minv = np.min(price_values)
        shift = 0.0
        if minv <= 0:
            shift = -minv + 1e-6
        price_pos = price_values + shift

 # Box-Coxfailedas log
        try:
 transformed_price, lambda_price = stats.boxcox(price_pos) # -> =N
            scaler = MinMaxScaler()
            normalized_price = scaler.fit_transform(transformed_price.reshape(-1, 1)).ravel()

            self.scalers['price'] = {
                'scaler': scaler,
                'method': 'box_cox_minmax',
                'lambda': float(lambda_price),
                'shift': float(shift),
            }
 print(f"Box-Cox okλ={lambda_price:.4f}shift={shift:.6f}")
        except Exception as e:
 print(f"Box-Cox failed{e} log ")
 # log 
            log_price = np.log(price_pos)
            scaler = MinMaxScaler()
            normalized_price = scaler.fit_transform(log_price.reshape(-1, 1)).ravel()

            self.scalers['price'] = {
                'scaler': scaler,
                'method': 'log_minmax',
                'shift': float(shift),
            }

 # 
        if normalized_price.shape[0] != len(df):
            raise ValueError(
 f"not: normalized_price={normalized_price.shape[0]}, df={len(df)}"
            )

 # ---- 3) mergeindex ----
        processed_data = processed_features.copy()
        processed_data[target_col] = pd.Series(normalized_price, index=df.index)
        processed_data['timestamp'] = df['timestamp'].values

        print(
 f"donefinaldata: {processed_data.shape} "
            f"(min={np.min(price_values):.2f}, max={np.max(price_values):.2f}, "
            f"mean={np.mean(price_values):.2f})"
        )
        return processed_data

    def create_sequences_for_tft(self, data, sequence_length=24, target_col='Price_CNI'):
 """asTFT cols - """
 print(f"TFT cols cols: {sequence_length}")

        feature_cols = [col for col in data.columns if col not in ['timestamp', target_col]]

 print(f"canfeature cols: {len(feature_cols)}")

        if len(feature_cols) == 0:
 print("warnhasfeature colsfeature")
 # feature
            data['hour'] = pd.to_datetime(data['timestamp']).dt.hour / 23.0
            data['dayofweek'] = pd.to_datetime(data['timestamp']).dt.dayofweek / 6.0
            feature_cols = ['hour', 'dayofweek']

 # standardizefeature
        try:
            feature_scaler = StandardScaler()
            features_scaled = feature_scaler.fit_transform(data[feature_cols])
            self.scalers['features'] = feature_scaler
        except Exception as e:
 print(f"featurestandardizefailed: {e}")
            features_scaled = data[feature_cols].values

 # cols
        X, y = [], []
        for i in range(sequence_length, len(data)):
            X.append(features_scaled[i - sequence_length:i])
            y.append(data[target_col].iloc[i])

        X = np.array(X)
        y = np.array(y)

 print(f" colsdone: X={X.shape}, y={y.shape}")

        return X, y, feature_cols

    def inverse_transform_price(self, normalized_price):
 """pricedata - """
        if 'price' not in self.scalers:
            return normalized_price

        scaler_info = self.scalers['price']

        try:
 # MinMaxstandardize
            if isinstance(normalized_price, (int, float)):
                normalized_price = np.array([normalized_price])

            scaled_back = scaler_info['scaler'].inverse_transform(normalized_price.reshape(-1, 1)).flatten()

 # 
            if scaler_info['method'] == 'box_cox_minmax':
                lambda_val = scaler_info['lambda']
                if lambda_val == 0:
                    original_price = np.exp(scaled_back)
                else:
                    original_price = np.power(lambda_val * scaled_back + 1, 1 / lambda_val)

            elif scaler_info['method'] == 'log_minmax':
                original_price = np.exp(scaled_back)

            else:  # minmax_only
                original_price = scaled_back

            return original_price

        except Exception as e:
 print(f"pricefailed: {e}")
 return normalized_price * 100 # 


# itsclassnot...
class SimpleTFT(nn.Module):
 """TFTmodel"""

    def __init__(self, input_dim, hidden_dim=64, sequence_length=24):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.sequence_length = sequence_length

        # Feature embedding
        self.feature_embedding = nn.Linear(input_dim, hidden_dim)

 # LSTMlayer
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True, dropout=0.1)

 # outputlayer9
        self.output_layer = nn.Linear(hidden_dim, 9)

        self.quantiles = [0.05, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 0.95]

    def forward(self, x):
        # Feature embedding
        embedded = self.feature_embedding(x)

        # LSTM
        lstm_out, _ = self.lstm(embedded)

 # output
        final_output = lstm_out[:, -1, :]

 # forecast
        quantile_predictions = self.output_layer(final_output)

        return quantile_predictions


class SimpleDSAC:
 """DSAC"""

    def __init__(self, state_dim, action_dim, lr=3e-4):
        self.state_dim = state_dim
        self.action_dim = action_dim

 # strategynetwork
        self.policy = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Softmax(dim=-1)
        )

 # Qnetwork
        self.q_network = nn.Sequential(
            nn.Linear(state_dim + 1, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

        self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.q_optimizer = torch.optim.Adam(self.q_network.parameters(), lr=lr)

        self.replay_buffer = []
        self.buffer_size = 5000

    def select_action(self, state, evaluate=False):
        state_tensor = torch.FloatTensor(state).unsqueeze(0)

        with torch.no_grad():
            action_probs = self.policy(state_tensor)
            if evaluate:
                action = action_probs.argmax().item()
            else:
                action = torch.multinomial(action_probs, 1).item()

        return action

    def store_transition(self, state, action, reward, next_state, done):
        if len(self.replay_buffer) >= self.buffer_size:
            self.replay_buffer.pop(0)
        self.replay_buffer.append((state, action, reward, next_state, done))

    def train(self, batch_size=64):
        if len(self.replay_buffer) < batch_size:
            return {}

 # trainprocess
        batch_indices = np.random.choice(len(self.replay_buffer), batch_size, replace=False)

        states = torch.FloatTensor([self.replay_buffer[i][0] for i in batch_indices])
        actions = torch.LongTensor([self.replay_buffer[i][1] for i in batch_indices])
        rewards = torch.FloatTensor([self.replay_buffer[i][2] for i in batch_indices])

 # strategygradientupdate
        action_probs = self.policy(states)
        selected_probs = action_probs.gather(1, actions.unsqueeze(1))
        policy_loss = -(torch.log(selected_probs) * rewards.unsqueeze(1)).mean()

        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()

        return {'policy_loss': policy_loss.item()}


class NZBatteryEnvironment:
 """battery"""

    def __init__(self, adapter, tft_model=None, region='UNI'):
        self.adapter = adapter
        self.tft_model = tft_model
        self.region = region

 # data
        self._prepare_data()

        # Battery parameters
        self.battery_params = {
            'max_capacity': 2.0,
            'max_power': 1.0,
            'efficiency': 0.9,
            'initial_soc': 0.5,
            'max_daily_cycles': 1.1,
            'cycle_cost': 0.01
        }

        self.action_space_size = 3
        self.state_dim = 16

        self.reset()

    def _prepare_data(self):
 """data"""
 print("data...")

        raw_data = self.adapter.load_nz_data()
        if raw_data is None:
 raise ValueError("loaddata")

        tft_features = self.adapter.create_tft_features(raw_data, self.region)
        self.processed_data = self.adapter.preprocess_for_tft(tft_features)

 # as15-minutefrequency
        self.trading_data = self._convert_to_trading_frequency()

    def _convert_to_trading_frequency(self):
 """as15-minutefrequency"""
        df_hourly = self.processed_data.set_index('timestamp')

 # to15-minute
 df_15min = df_hourly.resample('15T').ffill() # 
        df_15min['timestamp'] = df_15min.index
        df_15min = df_15min.reset_index(drop=True)

        return df_15min

    def reset(self):
 """"""
        self.current_step = 0
        self.soc = self.battery_params['initial_soc']
        self.daily_cycles_used = 0.0
        self.daily_profit = 0.0
 self.episode_length = 96 # 1

        max_start = len(self.trading_data) - self.episode_length - 1
        if max_start <= 0:
 raise ValueError("datanot")

        self.start_idx = random.randint(0, max_start)
        return self._get_state()

    def _get_state(self):
 """"""
        current_idx = self.start_idx + self.current_step

        if current_idx >= len(self.trading_data):
            current_idx = len(self.trading_data) - 1

        current_data = self.trading_data.iloc[current_idx]

 # pricefeature
        current_price = current_data['Price_CNI']
 price_features = [current_price] * 9 # 

        # Time features
        timestamp = current_data['timestamp']
        time_features = [
            timestamp.hour / 23.0,
            timestamp.dayofweek / 6.0,
            timestamp.month / 11.0,
            int(timestamp.weekday >= 5)
        ]

 uncertainty = 0.1 # not

        state = np.array([
            self.soc,
            *price_features,
            *time_features,
            self.daily_cycles_used,
            uncertainty
        ], dtype=np.float32)

        return state

    def step(self, action):
 """ rows"""
 # 
 action_mapping = {0: -1.0, 1: 0.0, 2: 1.0} # discharge, idle, charge
        power_action = action_mapping[action]

 # 
        if self.soc <= 0.05 and power_action < 0:
            power_action = 0.0
        elif self.soc >= 0.95 and power_action > 0:
            power_action = 0.0

 # updateSOC
        energy_change = power_action * 0.25 * self.battery_params['efficiency']
        self.soc = np.clip(
            self.soc + energy_change / self.battery_params['max_capacity'],
            0.0, 1.0
        )

 # computerevenue
        current_idx = self.start_idx + self.current_step
        if current_idx < len(self.trading_data):
            normalized_price = self.trading_data.iloc[current_idx]['Price_CNI']
            try:
                current_price = self.adapter.inverse_transform_price(np.array([normalized_price]))[0]
            except:
 current_price = normalized_price * 100 # 
        else:
            current_price = 0

        immediate_profit = -power_action * current_price * 0.25
        self.daily_profit += immediate_profit

 # compute
        reward = immediate_profit / 100.0

 # 
        self.current_step += 1
        done = self.current_step >= self.episode_length

        info = {
            'soc': self.soc,
            'power_action': power_action,
            'price': current_price,
            'immediate_profit': immediate_profit,
            'daily_profit': self.daily_profit,
            'cycles_used': self.daily_cycles_used
        }

        return self._get_state(), reward, done, info


def train_tft_simple(adapter, X, y, epochs=20):
 """ TFTtrain"""
 print("trainTFTmodel...")

    if len(X) == 0:
 print("warnhastraindataTFTtrain")
        return None

    # Data split
    split_idx = int(len(X) * 0.8)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

 print(f"train: {X_train.shape}, val: {X_val.shape}")

 # model
    model = SimpleTFT(input_dim=X.shape[-1], sequence_length=X.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

 # traincycle
    for epoch in range(epochs):
        model.train()

 # as
        X_tensor = torch.FloatTensor(X_train)
        y_tensor = torch.FloatTensor(y_train)

        optimizer.zero_grad()
        predictions = model(X_tensor)

 # medianforecast
 median_pred = predictions[:, 4] # 5
        loss = criterion(median_pred, y_tensor)

        loss.backward()
        optimizer.step()

        if epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                val_pred = model(torch.FloatTensor(X_val))[:, 4]
                val_loss = criterion(val_pred, torch.FloatTensor(y_val))

            print(f"Epoch {epoch + 1}: Train Loss = {loss.item():.6f}, Val Loss = {val_loss.item():.6f}")

 print("TFTtraindone!")
    return model


def train_dsac_simple(env, episodes=200):
 """ DSACtrain"""
 print("trainDSAC...")

    agent = SimpleDSAC(state_dim=env.state_dim, action_dim=env.action_space_size)

    episode_rewards = []
    episode_profits = []

    for episode in range(episodes):
        state = env.reset()
        episode_reward = 0
        episode_profit = 0
        done = False

        while not done:
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)

            agent.store_transition(state, action, reward, next_state, done)

            if len(agent.replay_buffer) > 64:
                agent.train()

            state = next_state
            episode_reward += reward
            episode_profit += info['immediate_profit']

        episode_rewards.append(episode_reward)
        episode_profits.append(episode_profit)

        if episode % 50 == 0:
            avg_profit = np.mean(episode_profits[-50:])
 print(f"Episode {episode}: avgprofit = {avg_profit:.2f} NZD")

 print("DSACtraindone!")
    return agent, episode_rewards, episode_profits


def run_complete_nz_training_pipeline(data_folder, region='UNI'):
 """ rowstrain - """
    print("=" * 60)
 print(f"datatrain - {region}")
    print("=" * 60)

    try:
 # 1. data
 print("\n1. data...")
        adapter = NZDataAdapter(data_folder)

        raw_data = adapter.load_nz_data()
        if raw_data is None:
 print("dataloadfailed!")
            return None

 print(f"rawdata: {raw_data.shape}")

 # 2. TFTfeature
 print("\n2. TFTfeature...")
        tft_features = adapter.create_tft_features(raw_data, region)
 print(f"TFTfeature: {tft_features.shape}")

 # 3. data
 print("\n3. data...")
        processed_data = adapter.preprocess_for_tft(tft_features)
 print(f": {processed_data.shape}")

 # 4. cols
 print("\n4. cols...")
        X, y, feature_names = adapter.create_sequences_for_tft(processed_data, sequence_length=24)

        if len(X) == 0:
 print(" colsfaileddatanot")
            return None

 print(f" colsdata: X={X.shape}, y={y.shape}")

 # 5. trainTFTmodel
 print("\n5. trainTFTmodel...")
        tft_model = train_tft_simple(adapter, X, y, epochs=20)

 # 6. 
 print("\n6. ...")
        env = NZBatteryEnvironment(adapter, tft_model, region)
 print(f"okdim: {env.state_dim}")

 # 7. trainDSAC
 print("\n7. trainDSAC...")
        agent, rewards, profits = train_dsac_simple(env, episodes=200)

 # 8. eval
 print("\n8. eval...")
        test_profits = []
        test_details = []

        for test_episode in range(10):
            state = env.reset()
            episode_profit = 0
            episode_actions = []
            episode_soc = []
            done = False

            while not done:
                action = agent.select_action(state, evaluate=True)
                next_state, reward, done, info = env.step(action)
                episode_profit += info['immediate_profit']
                episode_actions.append(action)
                episode_soc.append(info['soc'])
                state = next_state

            test_profits.append(episode_profit)
            test_details.append({
                'profit': episode_profit,
                'actions': episode_actions,
                'soc_trajectory': episode_soc
            })

 # computestats
        profits_array = np.array(test_profits)
        avg_profit = profits_array.mean()
        std_profit = profits_array.std()

 print(f"\n{region}:")
 print(f"avgprofit: {avg_profit:.2f} ± {std_profit:.2f} NZD")
 print(f"profit: {profits_array.max():.2f} NZD")
 print(f"profit: {profits_array.min():.2f} NZD")
 print(f"days: {np.sum(profits_array > 0)}/10")

 # 
        all_actions = []
        for detail in test_details:
            all_actions.extend(detail['actions'])

        action_counts = np.bincount(all_actions, minlength=3)
 action_names = ['discharge', 'idle', 'charge']

 print(f"\n:")
        for i, (name, count) in enumerate(zip(action_names, action_counts)):
            percentage = count / len(all_actions) * 100
 print(f" {name}: {count} ({percentage:.1f}%)")

        # Save results
        results = {
            'region': region,
            'adapter': adapter,
            'tft_model': tft_model,
            'agent': agent,
            'avg_profit': avg_profit,
            'std_profit': std_profit,
            'test_profits': test_profits,
            'test_details': test_details,
            'feature_names': feature_names,
            'training_history': {
                'rewards': rewards,
                'profits': profits
            }
        }

        return results

    except Exception as e:
        print(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def quick_test():
 """testdataload"""
 print("testdataload...")
    adapter = NZDataAdapter(DATA_FOLDER)
    data = adapter.load_nz_data()

    if data is not None:
 print(f"dataloadok: {data.shape}")
 print(f" cols: {data.columns[:10].tolist()}")

 # price cols
        price_cols = [col for col in data.columns if 'Price_' in col]
 print(f"price cols: {price_cols}")

        # Check data quality
 print(f"missingvaluecount: {data.isnull().sum().sum()}")
 print(f"value colscount: {len(data.select_dtypes(include=[np.number]).columns)}")

 # testpricedata
        try:
            price_data, region = adapter.extract_price_data(data, 'UNI')
 print(f"pricedataok: {price_data.shape}, : {region}")

 # pricestats
            price_values = price_data['Price_CNI'].values
            print(
                f"Price statistics: min={price_values.min():.2f}, max={price_values.max():.2f}, mean={price_values.mean():.2f}")

            return True
        except Exception as e:
 print(f"pricedatafailed: {e}")
            return False
    else:
 print("dataloadfailed")
        return False


# rows
if __name__ == "__main__":
 print("data + TFT + DSAC train")
    print("=" * 60)

 # rowstest
 print("step 1: testdataload")
    if quick_test():
 print("✓ dataloadtest")

 print("\nstep 2: rowstrain")
        results = run_complete_nz_training_pipeline(DATA_FOLDER, region='UNI')

        if results:
            print("\n" + "=" * 60)
 print("trainokdone!")
            print("=" * 60)
 print(f": {results['region']}")
 print(f"avgprofit: {results['avg_profit']:.2f} NZD")
 print(f"profitstd: {results['std_profit']:.2f} NZD")
 print(f"profitrange: {min(results['test_profits']):.2f} - {max(results['test_profits']):.2f} NZD")

 # 
 print(f"\nmodel:")
 print(f"- featurecount: {len(results['feature_names'])}")
 print(f"- TFTmodel: {'alreadytrain' if results['tft_model'] else 'train'}")
 print(f"- DSAC: alreadytrain")

 print(f"\nstep:")
 print(f"1. not: run_complete_nz_training_pipeline(DATA_FOLDER, 'OTA')")
 print(f"2. params")
 print(f"3. trainresults")

        else:
 print("trainfailederror")
    else:
 print("✗ dataloadtestfaileddatafilepath")

print("\nloaddonecan rowsbelow:")
print("1. quick_test() - testdataload")
print("2. run_complete_nz_training_pipeline(DATA_FOLDER, 'UNI') - rowstrain")