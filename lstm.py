import warnings 
import requests 
import numpy as np 
import pandas as pd 
import datetime 
import apimoex 
import matplotlib.pyplot as plt 
import logging 
 
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score 
from sklearn.model_selection import TimeSeriesSplit 
from sklearn.preprocessing import MinMaxScaler 
from statsmodels.tsa.stattools import adfuller 
 
import tensorflow as tf 
from tensorflow.keras.models import Sequential 
from tensorflow.keras.layers import LSTM, Dense, Dropout 
from tensorflow.keras.regularizers import l2 
from tensorflow.keras.callbacks import EarlyStopping 
 
import optuna 
from statsmodels.tsa.stattools import adfuller  # тест Дики–Фуллера 
 
# Проверка стационарности 
def check_stationarity(series, alpha=0.05): 
    # Тест Дики-Фуллера возвращает stat, pvalue, usedlag, nobs, critical values, 
icbest 
    stat, p, *rest = adfuller(series.flatten(), autolag='AIC') 
    if p < alpha: 
        logging.info(f"Ряд стационарен (p={p:.4f} < {alpha})") 
    else: 
        logging.info(f"Ряд нестационарен (p={p:.4f} ≥ {alpha})") 
    return p 
 
# Настройка логирования 
target_logger = logging.getLogger() 
target_logger.setLevel(logging.INFO) 
 
# Константы 
SECURITY = 'GAZP' 
START_DATE = '2018-01-01' 
LSTM_SPLITS = 5 
EPOCHS = 30 
BATCH_SIZE = 32 
MC_SAMPLES = 50 
N_TRIALS = 10 
N_JOBS = 4 
 
# Кэширование данных 
data_cache = {} 
 
def smape(y_true, y_pred): 
    denom = (np.abs(y_true) + np.abs(y_pred)) 
    denom[denom == 0] = 1 
    return 100 * np.mean(2 * np.abs(y_pred - y_true) / denom) 
 
# Извлечение и предварительная обработка данных 
def get_stock_data(security=SECURITY, start_date=START_DATE): 
    if 'df' not in data_cache: 
        with requests.Session() as session: 
            raw = apimoex.get_market_candles(session, security, interval=24, start=start_date) 
        df = pd.DataFrame(raw) 
        df['begin'] = pd.to_datetime(df['begin']) 
        df.set_index('begin', inplace=True) 
        df = df[['close']].rename(columns={'close':'price'}) 
        df = df[~df.index.duplicated(keep='last')].asfreq('D').ffill() 
        series = df['price'].values.reshape(-1,1) 
        scaler = MinMaxScaler(feature_range=(-1, 1)).fit(series) 
        scaled = scaler.transform(series) 
        data_cache.update({'df':df, 'series':series, 'scaled':scaled, 
'scaler':scaler}) 
        logging.info("Data fetched and scaled.") 
    return data_cache['df'], data_cache['series'], data_cache['scaled'], 
data_cache['scaler'] 
 
# Подготовка данных 
def create_dataset(series, look_back): 
    X, y = [], [] 
    for i in range(len(series) - look_back): 
        X.append(series[i:(i+look_back)]) 
        y.append(series[i+look_back]) 
    return np.array(X), np.array(y) 
 
# Модель LSTM 
def build_lstm(input_shape, n_units, dropout, l2_reg, lr): 
    model = Sequential([ 
        LSTM(n_units, input_shape=input_shape, kernel_regularizer=l2(l2_reg)), 
        Dropout(dropout), 
        Dense(n_units//4, activation='relu', kernel_regularizer=l2(l2_reg)), 
        Dense(1) 
    ]) 
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr), 
loss='mse') 
    return model 
 
# Monte Carlo CI для однодневного прогноза 
def predict_with_confidence(model, last_seq, scaler, mc_samples=MC_SAMPLES, 
alpha=0.05): 
    preds = [] 
    seq = tf.convert_to_tensor(last_seq.reshape(1,*last_seq.shape), 
dtype=tf.float32) 
    for _ in range(mc_samples): 
        p = model(seq, training=True) 
        preds.append(p.numpy().flatten()) 
    arr = np.array(preds) 
    res = scaler.inverse_transform(arr) 
    lower, upper = np.percentile(res, [100*alpha/2, 100*(1-alpha/2)]) 
    mean = res.mean() 
    return mean, lower, upper 
 
# Optuna 
def objective(trial): 
    params = { 
        'n_units':      trial.suggest_categorical('n_units', [64,128]), 
        'dropout':      trial.suggest_float('dropout', 0.0,0.2), 
        'l2_reg':       trial.suggest_float('l2_reg',1e-6,1e-3,log=True), 
        'lr':           trial.suggest_float('lr',1e-4,1e-3,log=True), 
        'look_back':    trial.suggest_int('look_back',30,60) 
    } 
    _, _, scaled, _ = get_stock_data() 
    tscv = TimeSeriesSplit(n_splits=LSTM_SPLITS) 
    rmses = [] 
    for tr, te in tscv.split(scaled): 
 
        train, test = scaled[tr], scaled[te] 
        X_tr, y_tr = create_dataset(train, params['look_back']) 
        comb = np.concatenate((train[-params['look_back']:], test)) 
        X_te, y_te = create_dataset(comb, params['look_back']) 
        X_tr = X_tr.reshape(-1,params['look_back'],1) 
        X_te = X_te.reshape(-1,params['look_back'],1) 
        model = build_lstm((params['look_back'],1), 
                           params['n_units'], params['dropout'], 
                           params['l2_reg'], params['lr']) 
        es = EarlyStopping(monitor='val_loss', patience=2, 
restore_best_weights=True) 
        model.fit(X_tr,y_tr,epochs=EPOCHS,batch_size=BATCH_SIZE, 
                  validation_split=0.1,callbacks=[es],verbose=0) 
        y_pred = model.predict(X_te) 
        rmses.append(mean_squared_error(y_te.reshape(-1,1), y_pred, 
squared=False)) 
    return np.mean(rmses) 
 
# Кросс-валидация 
def cross_validate_and_plot(params): 
    df, _, scaled, scaler = get_stock_data() 
    tscv = TimeSeriesSplit(n_splits=LSTM_SPLITS) 
    for i,(tr,te) in enumerate(tscv.split(scaled),start=1): 
        train, test = scaled[tr], scaled[te] 
        td, vd = df.index[tr], df.index[te] 
        logging.info(f"Fold {i}: Train {td[0].date()}–{td[-1].date()}, Test 
{vd[0].date()}–{vd[-1].date()}") 
        X_tr, y_tr = create_dataset(train, params['look_back']) 
        comb = np.concatenate((train[-params['look_back']:], test)) 
        X_te, y_te = create_dataset(comb, params['look_back']) 
        X_tr = X_tr.reshape(-1,params['look_back'],1) 
        X_te = X_te.reshape(-1,params['look_back'],1) 
        model = build_lstm((params['look_back'],1), 
                        params['n_units'], params['dropout'], 
                        params['l2_reg'], params['lr']) 
        es = EarlyStopping(monitor='val_loss',patience=2,restore_best_weights=True) 
        model.fit(X_tr,y_tr,epochs=EPOCHS,batch_size=BATCH_SIZE, 
               validation_split=0.1,callbacks=[es],verbose=0) 
        y_pred = model.predict(X_te) 
        pred_r = scaler.inverse_transform(y_pred) 
        true_r = scaler.inverse_transform(y_te.reshape(-1,1)) 
        rmse = mean_squared_error(true_r,pred_r,squared=False) 
        mae  = mean_absolute_error(true_r,pred_r) 
        sm   = smape(true_r.flatten(),pred_r.flatten()) 
        r2   = r2_score(true_r,pred_r) if len(true_r)>1 else np.nan 
        logging.info(f"Fold {i} metrics -> RMSE={rmse:.2f}, MAE={mae:.2f}, 
SMAPE={sm:.2f}%, R2={r2:.3f}") 
        plt.figure(figsize=(10,5)) 
        plt.plot(vd, true_r.flatten(),marker='o',label='Реальные') 
        plt.plot(vd, pred_r.flatten(),linestyle='--',marker='x',label='Прогноз') 
        plt.title(f'Fold {i} LSTM: Прогноз vs Факт') 
        plt.xlabel('Дата'); plt.ylabel('Цена, ₽') 
        plt.legend(); plt.grid(True); plt.show() 
 
# Однодневный прогноз с CI 
def one_step_forecast_with_ci(model, scaler, df, look_back): 
    last_seq = data_cache['scaled'][-look_back:] 
    mean, low, high = predict_with_confidence(model, last_seq, scaler) 
    fdate = df.index[-1] + pd.Timedelta(days=1) 
    plt.figure(figsize=(10,5)) 
    plt.plot(df.index,df['price'],label='Hist') 
    plt.scatter([fdate],[mean],color='red',label='Forecast') 

plt.fill_between([fdate],[low],[high],color='red',alpha=0.3,label='CI95%') 
plt.title('One-day 
Forecast');plt.xlabel('Date');plt.ylabel('Price');plt.legend();plt.grid(True);plt.
show() 
logging.info(f"Прогноз LSTM на 2025-05-07: {mean:.2f}, ДИ95%=[{low:.2f},{high:.2f}]") 
return {'date':fdate,'mean':mean,'lower':low,'upper':high} 
if __name__ == '__main__': 
df, series, scaled, scaler = get_stock_data() 
check_stationarity(series) 
adf_res = adfuller(series.flatten()) 
logging.info(f"ADF Statistic: {adf_res[0]:.4f}, p-value: {adf_res[1]:.4f}") 
study = optuna.create_study(direction='minimize') 
study.optimize(objective, n_trials=N_TRIALS, n_jobs=N_JOBS) 
best = study.best_params 
logging.info(f"Best params: {best}") 
cross_validate_and_plot(best) 
X_full, y_full = create_dataset(scaled, best['look_back']) 
X_full = X_full.reshape(-1, best['look_back'], 1) 
final_model = build_lstm((best['look_back'],1), best['n_units'], 
best['dropout'], best['l2_reg'], best['lr']) 
esf = EarlyStopping(monitor='loss', patience=3, restore_best_weights=True) 
final_model.fit(X_full, y_full, epochs=EPOCHS, batch_size=BATCH_SIZE, 
callbacks=[esf], verbose=0) 
one_step_forecast_with_ci(final_model, scaler, df, best['look_back']) 
