import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow import keras
import os
import datetime
import tempfile

# Keras Tuner
import keras_tuner as kt

st.set_page_config(layout="wide", page_title="Daily Min Temp - Melbourne (ANN + Tuner)")

DATA_PATH = "C:\Users\student.LAB11\Downloads\archive (3)\daily-minimum-temperatures-in-me.csv"

# ---------- Utility functions ----------
@st.cache_data
def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    # Ensure date parsing
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date').reset_index(drop=True)
    else:
        st.error('CSV must contain a Date column')
    return df


def plot_timeseries(df):
    fig, ax = plt.subplots(figsize=(12,4))
    ax.plot(df['Date'], df['Temp'], lw=0.8)
    ax.set_title('Daily Minimum Temperature (Melbourne)')
    ax.set_xlabel('Date')
    ax.set_ylabel('Temp (°C)')
    plt.tight_layout()
    return fig


def add_lag_features(df, lags=7):
    df_lag = df.copy()
    for lag in range(1, lags+1):
        df_lag[f'lag_{lag}'] = df_lag['Temp'].shift(lag)
    df_lag = df_lag.dropna().reset_index(drop=True)
    return df_lag


def detect_outliers_iqr(series):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return lower, upper


def build_model(hp, input_shape):
    model = keras.Sequential()
    # Number of hidden layers
    n_layers = hp.Int('n_layers', 1, 4, default=2)
    for i in range(n_layers):
        units = hp.Int(f'units_{i}', min_value=8, max_value=256, step=8, default=64)
        if i == 0:
            model.add(keras.layers.Dense(units, activation=hp.Choice('activation', ['relu','tanh','selu']), input_shape=(input_shape,)))
        else:
            model.add(keras.layers.Dense(units, activation=hp.Choice('activation', ['relu','tanh','selu'])))
        # optional dropout after each hidden layer
        dropout_rate = hp.Float(f'dropout_{i}', 0.0, 0.6, step=0.05, default=0.2)
        if dropout_rate > 0:
            model.add(keras.layers.Dropout(dropout_rate))
    model.add(keras.layers.Dense(1, activation='linear'))

    optimizer_choice = hp.Choice('optimizer', ['adam','rmsprop','sgd'])
    lr = hp.Float('learning_rate', 1e-4, 1e-2, sampling='log', default=1e-3)
    if optimizer_choice == 'adam':
        optimizer = keras.optimizers.Adam(learning_rate=lr)
    elif optimizer_choice == 'rmsprop':
        optimizer = keras.optimizers.RMSprop(learning_rate=lr)
    else:
        optimizer = keras.optimizers.SGD(learning_rate=lr)

    loss_choice = hp.Choice('loss', ['mse','mae'])
    model.compile(optimizer=optimizer, loss=loss_choice, metrics=[keras.metrics.RootMeanSquaredError(), keras.metrics.MeanAbsoluteError()])
    return model

# ---------- Streamlit layout ----------
st.title('Daily Minimum Temperatures — Melbourne')
st.sidebar.header('Controls')

uploaded = st.sidebar.file_uploader('Upload CSV (if not using default dataset path)', type=['csv'])

if uploaded is not None:
    # Save uploaded to temporary path
    tmpdir = tempfile.gettempdir()
    local_path = os.path.join(tmpdir, 'uploaded_daily_min_temp.csv')
    with open(local_path, 'wb') as f:
        f.write(uploaded.getbuffer())
    DATA_PATH = local_path

if not os.path.exists(DATA_PATH):
    st.warning(f'No dataset found at {DATA_PATH}. Please upload CSV via the side panel or place it at ./data/...')
    st.stop()

# Load data
df = load_data(DATA_PATH)

st.sidebar.subheader('EDA options')
show_ts = st.sidebar.checkbox('Show time series', value=True)
show_stats = st.sidebar.checkbox('Show descriptive stats', value=True)
show_dist = st.sidebar.checkbox('Show distribution & skewness', value=True)

if show_ts:
    st.subheader('Time Series')
    st.pyplot(plot_timeseries(df))

if show_stats:
    st.subheader('Descriptive statistics')
    st.write(df.describe())

# Distribution and skewness
if show_dist:
    st.subheader('Distribution & Skewness')
    fig, ax = plt.subplots(1,2, figsize=(12,4))
    sns.histplot(df['Temp'], ax=ax[0], kde=True)
    ax[0].set_title('Histogram of Temp')
    sns.boxplot(x=df['Temp'], ax=ax[1])
    ax[1].set_title('Boxplot of Temp')
    st.pyplot(fig)
    skewness = df['Temp'].skew()
    st.write(f'Skewness of Temp: {skewness:.4f}')

# Transformations if needed
st.sidebar.subheader('Preprocessing')
apply_power_transform = st.sidebar.checkbox('Apply Yeo-Johnson power transform (if skewed)', value=False)
handle_outliers = st.sidebar.checkbox('Handle outliers (IQR cap)', value=True)
lag_days = st.sidebar.slider('Number of lag days to create (for supervised framing)', min_value=1, max_value=30, value=7)

# Frame supervised problem
df_lag = add_lag_features(df, lags=lag_days)
st.write(f'Prepared dataset with lag features: {df_lag.shape[0]} rows, {df_lag.shape[1]} columns')

# Check skewness after lags (Temp target)
if apply_power_transform:
    pt = PowerTransformer(method='yeo-johnson')
    # Note: we transform only the target; you could transform features too
    df_lag['Temp_trans'] = pt.fit_transform(df_lag[['Temp']])
    st.write('Applied Yeo-Johnson transform to target. Use Temp_trans as target for modeling if selected later.')

# Outlier detection and capping
if handle_outliers:
    lower, upper = detect_outliers_iqr(df_lag['Temp'])
    st.write(f'IQR capping thresholds for Temp: lower={lower:.3f}, upper={upper:.3f}')
    df_lag['Temp_cap'] = df_lag['Temp'].clip(lower=lower, upper=upper)
else:
    df_lag['Temp_cap'] = df_lag['Temp']

# Feature matrix and target selection
use_transformed_target = st.sidebar.checkbox('Use transformed target (Temp_trans) if available', value=False)
if use_transformed_target and 'Temp_trans' in df_lag.columns:
    target_col = 'Temp_trans'
else:
    target_col = 'Temp_cap'

feature_cols = [c for c in df_lag.columns if c.startswith('lag_')]
X = df_lag[feature_cols].values
y = df_lag[target_col].values.reshape(-1,1)

st.subheader('Feature preview')
st.write(df_lag[['Date']+feature_cols+[target_col]].head())

# Train-test split: time-series aware (no shuffle)
split_frac = st.sidebar.slider('Train fraction (time-series split)', 0.5, 0.95, 0.8)
split_idx = int(len(X)*split_frac)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

st.write(f'Train rows: {len(X_train)}, Test rows: {len(X_test)}')

# Scaling
apply_scaling = st.sidebar.checkbox('Apply Standard scaling to features', value=True)
if apply_scaling:
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    # Save scaler for later
else:
    scaler = None

# Option to run Keras Tuner
st.sidebar.subheader('Modeling / Tuning')
run_tuner = st.sidebar.button('Run KerasTuner search')
max_epochs = st.sidebar.number_input('Max epochs for training', min_value=5, max_value=500, value=100)
objective_metric = st.sidebar.selectbox('Tuner objective', ['val_root_mean_squared_error', 'val_loss'])

# Training callbacks common
checkpoint_dir = './model_checkpoints'
os.makedirs(checkpoint_dir, exist_ok=True)

# If user clicks tuner, run tuner
if run_tuner:
    st.info('Starting KerasTuner Hyperband search. This can take a while depending on compute.')
    tuner = kt.Hyperband(lambda hp: build_model(hp, input_shape=X_train.shape[1]),
                         objective=objective_metric,
                         max_epochs=30,
                         factor=3,
                         directory='kt_dir',
                         project_name='melb_temp_tuning')

    stop_early = keras.callbacks.EarlyStopping(monitor='val_loss', patience=5)

    tuner.search(X_train, y_train, epochs=30, validation_split=0.2, callbacks=[stop_early])
    st.write('Search complete.')
    best_hps = tuner.get_best_hyperparameters(num_trials=3)
    for i, h in enumerate(best_hps):
        st.write(f'=== Best hp #{i+1} ===')
        st.write(h.values)

    # Build best model and train fully
    best_model = tuner.hypermodel.build(best_hps[0])
    callbacks = [
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(os.path.join(checkpoint_dir, 'best_model.h5'), save_best_only=True, monitor='val_loss')
    ]
    history = best_model.fit(X_train, y_train, validation_split=0.2, epochs=max_epochs, callbacks=callbacks, verbose=1)

    # Evaluate
    preds = best_model.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, preds)
    st.write({'mse':mse, 'rmse':rmse, 'mae':mae})
    st.success('Tuning + training finished. Best model saved to model_checkpoints/best_model.h5')

# Option to train a custom model with chosen hyperparams
st.sidebar.subheader('Train custom model')
train_custom = st.sidebar.button('Train custom ANN now')
if train_custom:
    n_hidden = st.sidebar.slider('Hidden layers', 1, 4, 2)
    units = st.sidebar.slider('Units per layer', 8, 256, 64, step=8)
    activation = st.sidebar.selectbox('Activation', ['relu','tanh','selu'])
    dropout_rate = st.sidebar.slider('Dropout rate', 0.0, 0.6, 0.2, step=0.05)
    optimizer = st.sidebar.selectbox('Optimizer', ['adam','rmsprop','sgd'])
    learning_rate = float(st.sidebar.text_input('Learning rate', value='0.001'))
    loss = st.sidebar.selectbox('Loss', ['mse','mae'])

    # Build custom model
    model = keras.Sequential()
    model.add(keras.layers.InputLayer(input_shape=(X_train.shape[1],)))
    for i in range(n_hidden):
        model.add(keras.layers.Dense(units, activation=activation))
        if dropout_rate > 0:
            model.add(keras.layers.Dropout(dropout_rate))
    model.add(keras.layers.Dense(1, activation='linear'))

    if optimizer == 'adam':
        opt = keras.optimizers.Adam(learning_rate=learning_rate)
    elif optimizer == 'rmsprop':
        opt = keras.optimizers.RMSprop(learning_rate=learning_rate)
    else:
        opt = keras.optimizers.SGD(learning_rate=learning_rate)

    model.compile(optimizer=opt, loss=loss, metrics=[keras.metrics.RootMeanSquaredError(), keras.metrics.MeanAbsoluteError()])

    callbacks = [
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(os.path.join(checkpoint_dir, 'custom_best.h5'), save_best_only=True, monitor='val_loss')
    ]

    history = model.fit(X_train, y_train, validation_split=0.2, epochs=max_epochs, callbacks=callbacks)
    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, preds)
    st.write({'mse':mse, 'rmse':rmse, 'mae':mae})
    st.success('Custom training finished. Model saved to model_checkpoints/custom_best.h5')

# If any trained model saved, allow user to compare
st.sidebar.subheader('Compare saved models')
if os.path.exists(os.path.join(checkpoint_dir, 'best_model.h5')) or os.path.exists(os.path.join(checkpoint_dir, 'custom_best.h5')):
    compare = st.sidebar.button('Load & compare saved models')
    if compare:
        results = []
        for fname in ['best_model.h5','custom_best.h5']:
            path = os.path.join(checkpoint_dir, fname)
            if os.path.exists(path):
                m = keras.models.load_model(path)
                p = m.predict(X_test)
                mse = mean_squared_error(y_test, p)
                rmse = np.sqrt(mse)
                mae = mean_absolute_error(y_test, p)
                results.append({'model':fname, 'mse':mse, 'rmse':rmse, 'mae':mae})
        st.write(pd.DataFrame(results))

st.markdown('---')
st.write('Notes & tips:\n- This dataset is a single-station daily minimum temperature time series. Using lag features is a simple way to convert to supervised learning for ANN.\n- For more advanced forecasting, consider LSTM/GRU models, ARIMA/SARIMA, or hybrid approaches.\n- KerasTuner Hyperband is used here; feel free to change to RandomSearch or Bayesian optimization if desired.')

# End of file
