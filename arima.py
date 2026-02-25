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
from statsmodels.tsa.arima.model import ARIMA 
from statsmodels.tsa.stattools import adfuller 
 
# Настройка логирования 
logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s [%(levelname)s] %(message)s', 
                    handlers=[logging.StreamHandler()]) 
warnings.filterwarnings("ignore", category=UserWarning, module="statsmodels") 
 
# Глобальные константы 
SECURITY = 'GAZP' 
START_DATE = '2018-01-01' 
 
 
def get_stock_data(security=SECURITY, start_date=START_DATE): 
    try: 
        with requests.Session() as session: 
            data = apimoex.get_market_candles(session, security, interval=24, 
start=start_date) 
        df = pd.DataFrame(data) 
        df['begin'] = pd.to_datetime(df['begin']).dt.date 
        df.set_index('begin', inplace=True) 
        df = df[['close']].rename(columns={'close': 'price'}) 
        df.index = pd.DatetimeIndex(df.index) 
        df = df[~df.index.duplicated(keep='last')].asfreq('D').ffill() 
        logging.info("Получены данные с MOEX") 
        return df 
    except Exception as e: 
        logging.error(f"Ошибка при получении данных с MOEX: {e}") 
        return pd.DataFrame() 
 
 
def mean_absolute_percentage_error(y_true, y_pred): 
    y_true, y_pred = np.array(y_true), np.array(y_pred) 
    return np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, 1, y_true))) * 100 

 
def find_best_arima_params(series, p_range=range(0, 3), d_range=range(0, 2), 
q_range=range(0, 3)): 
    best_aic = np.inf 
    best_order = None 
    for p in p_range: 
        for d in d_range: 
            for q in q_range: 
                try: 
                    fit = ARIMA(series, order=(p, d, q)).fit() 
                    logging.info(f"Пробуем ARIMA({p},{d},{q}) AIC={fit.aic:.2f}") 
                    if fit.aic < best_aic: 
                        best_aic = fit.aic 
                        best_order = (p, d, q)
 
                except Exception as e: 
                    logging.warning(f"Не удалось ARIMA({p},{d},{q}): {e}") 
    logging.info(f"Лучший порядок ARIMA: {best_order} с AIC={best_aic:.2f}") 
    return best_order 
 
 
def forecast_stock_price(security=SECURITY): 
    df = get_stock_data(security, START_DATE) 
    if df.empty: 
        logging.error("Нет данных для прогнозирования.") 
        return None, None, None 
 
    adf_res = adfuller(df['price'], autolag='AIC') 
    logging.info("=== Augmented Dickey–Fuller Test ===") 
    logging.info(f"ADF Statistic: {adf_res[0]:.4f}, p-value: {adf_res[1]:.4f}") 
    for lvl, crit in adf_res[4].items(): 
        logging.info(f"  Critical Value ({lvl}): {crit:.4f}") 
    logging.info("→ Ряд " + ("стационарен" if adf_res[1] < 0.05 else 
"нестационарен")) 
 
    best_order = find_best_arima_params(df['price']) 
    if best_order is None: 
        logging.error("Не удалось подобрать параметры ARIMA.") 
        return df, None, None 
 
    fit = ARIMA(df['price'], order=best_order).fit() 
    fcast = fit.get_forecast(steps=1) 
    y_pred = fcast.predicted_mean.iloc[0] 
    ci = fcast.conf_int(alpha=0.05).iloc[0] 
    lower, upper = ci[0], ci[1] 
 
    # Визуализация 
    next_day = df.index[-1] + datetime.timedelta(days=1) 
    plt.figure(figsize=(10, 5)) 
    plt.plot(df.index, df['price'], label='Исторические') 
    plt.scatter([next_day], [y_pred], color='red', label='Прогноз') 
    plt.fill_betweenx( 
        [lower, upper], 
        next_day - datetime.timedelta(hours=12), 
        next_day + datetime.timedelta(hours=12), 
        color='red', alpha=0.2, label='95% CI' 
    ) 
    plt.title(f'ARIMA{best_order} прогноз for {SECURITY}') 
    plt.legend(); plt.grid(True); plt.show() 
 
    logging.info(f"Прогноз: {y_pred:.2f}, CI95%=[{lower:.2f}, {upper:.2f}]") 
    return df, y_pred, best_order 
 
 
def time_series_cross_validation(df, order, n_splits=5): 
    """ 
    Скользящая кросс-валидация для временных рядов. 
    Возвращает метрики по каждому фолду и их средние значения. 
    """ 
    tscv = TimeSeriesSplit(n_splits=n_splits) 
    metrics = [] 
 
    for fold, (train_idx, test_idx) in enumerate(tscv.split(df), start=1): 
        # Определение границ дат 
        train_dates = df.index[train_idx][[0, -1]] 
        test_dates = df.index[test_idx][[0, -1]] 
        logging.info( 
            f"Fold {fold}: Train dates {train_dates[0].date()}–{train_dates[1].date()}, " 
            f"Test dates {test_dates[0].date()}–{test_dates[-1].date()}" 
        ) 
 
        train, test = df.iloc[train_idx], df.iloc[test_idx] 
        history = list(train['price']) 
        preds = [] 
 
        for actual in test['price']: 
            fit = ARIMA(history, order=order).fit() 
            preds.append(fit.forecast(1)[0]) 
            history.append(actual) 
 
        y_true = test['price'].values 
        y_pred = np.array(preds) 
        rmse = np.sqrt(mean_squared_error(y_true, y_pred)) 
        mae = mean_absolute_error(y_true, y_pred) 
        mape = mean_absolute_percentage_error(y_true, y_pred) 
        r2 = r2_score(y_true, y_pred) 
 
        logging.info( 
            f"Fold {fold} metrics -> RMSE={rmse:.2f}, MAE={mae:.2f}, " 
            f"MAPE={mape:.2f}%, R2={r2:.3f}" 
        ) 
 
        # Визуализация для каждого фолда 
        plt.figure(figsize=(12, 6)) 
        plt.plot(test.index, y_true, label='Реальные цены, ₽', marker='o') 
        plt.plot(test.index, y_pred, label='Прогноз', linestyle='--', marker='x') 
        plt.title(f'Fold {fold} Прогноз vs Реальность') 
        plt.legend(); plt.grid(True); plt.show() 
 
        metrics.append({'fold': fold, 'rmse': rmse, 'mae': mae, 'mape': mape, 
'r2': r2}) 
 
    avg = { 
        'rmse': np.mean([m['rmse'] for m in metrics]), 
        'mae': np.mean([m['mae'] for m in metrics]), 
        'mape': np.mean([m['mape'] for m in metrics]), 
        'r2': np.mean([m['r2'] for m in metrics]) 
    } 
    logging.info( 
        f"CV Average -> RMSE={avg['rmse']:.2f}, MAE={avg['mae']:.2f}, " 
        f"MAPE={avg['mape']:.2f}%, R2={avg['r2']:.3f}" 
    ) 
    return metrics, avg 
 
 
if __name__ == '__main__': 
    df, forecast_val, best_order = forecast_stock_price() 
    if df is not None and forecast_val is not None and best_order: 
        cv_metrics, cv_avg = time_series_cross_validation(df, best_order, 
n_splits=5)м