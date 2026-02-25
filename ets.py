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
from statsmodels.tsa.holtwinters import ExponentialSmoothing 
from statsmodels.tools.sm_exceptions import ConvergenceWarning 
from statsmodels.tsa.stattools import adfuller        # ← добавили импорт 
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf 
 
# Настройка логирования 
logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s [%(levelname)s] %(message)s', 
                    handlers=[logging.StreamHandler()]) 
 
# Подавление предупреждений 
warnings.filterwarnings("ignore", category=UserWarning, module="statsmodels") 
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*overflow.*") 
warnings.filterwarnings("ignore", category=ConvergenceWarning) 
 
# Глобальные константы 
SECURITY = 'GAZP' 
START_DATE = '2018-01-01' 
Z_VALUE = 1.96  # для 95% доверительного интервала 
 
def get_stock_data(security=SECURITY, start_date=START_DATE): 
    """Получение и предобработка исторических цен акции.""" 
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
        logging.error(f"Ошибка при получении данных: {e}") 
        return pd.DataFrame() 
 
def mean_absolute_percentage_error(y_true, y_pred): 
    y_true, y_pred = np.array(y_true), np.array(y_pred) 
    return np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, 1, y_true))) * 
100 
 
def check_stationarity(series, alpha=0.05): 
    """ 
    Проверка стационарности ряда тестом Дики–Фуллера. 
    Выводит в консоль и в лог сообщение «ряд стационарен» или «ряд нестационарен». 
    """ 
    result = adfuller(series, autolag='AIC') 
    p_value = result[1] 
    if p_value < alpha: 
 
        message = "ряд стационарен" 
    else: 
        message = "ряд нестационарен" 
    logging.info(f"ADF p-value={p_value:.4f} → {message}") 
    print(message) 
    return message 
 
def find_best_ets_params(series, trend_options=[None, 'add', 'mul'], 
                         seasonal_options=[None, 'add', 'mul'], 
seasonal_periods=5): 
    """Перебор структурных параметров ETS по AICc.""" 
    best_aicc = np.inf 
    best_cfg = None 
    best_model = None 
    for trend in trend_options: 
        for seasonal in seasonal_options: 
            sp = seasonal_periods if seasonal else None 
            try: 
                model = ExponentialSmoothing(series, 
                                             trend=trend, 
                                             seasonal=seasonal, 
                                             seasonal_periods=sp, 
                                             initialization_method='estimated') 
                fit = model.fit(optimized=True) 
                if fit.aicc < best_aicc: 
                    best_aicc, best_cfg, best_model = fit.aicc, (trend, seasonal, 
sp), fit 
                logging.info(f"ETS(trend={trend}, seasonal={seasonal}, sp={sp}) → 
AICc={fit.aicc:.2f}") 
            except Exception as e: 
                logging.warning(f"Ошибка ETS(trend={trend}, seasonal={seasonal}, 
sp={sp}): {e}") 
    if best_cfg is None: 
        logging.error("Не найдена подходящая конфигурация ETS.") 
        return None, None 
    logging.info(f"Лучшие ETS: trend={best_cfg[0]}, seasonal={best_cfg[1]}, 
sp={best_cfg[2]}, AICc={best_aicc:.2f}") 
    return best_cfg, best_model 
 
def forecast_stock_price_ets(security=SECURITY): 
    """Прогноз на следующий день + проверка стационарности + доверительный интервал по остаткам.""" 
    df = get_stock_data(security) 
    if df.empty: 
        return None, None, None 
    # Проверяем стационарность 
    check_stationarity(df['price']) 
    cfg, fit = find_best_ets_params(df['price']) 
    if fit is None: 
        return df, None, None 
    # Прогноз 
    forecast = fit.forecast(1) 
    y_hat = forecast.iloc[0] 
 
    # ДИ по σ остатков 
    resid = df['price'] - fit.fittedvalues 
    sigma = np.std(resid) 
    ci_lower = y_hat - Z_VALUE * sigma 
    ci_upper = y_hat + Z_VALUE * sigma 
 
    # Визуализация прогноза + ДИ 
    next_date = df.index[-1] + datetime.timedelta(days=1) 
    plt.figure(figsize=(10,5)) 
 
    plt.plot(df.index, df['price'], label='Исторические цены') 
    plt.scatter([next_date], [y_hat], color='red', label='Прогноз', zorder=5) 
    plt.fill_between([next_date], [ci_lower], [ci_upper], color='red', alpha=0.2, 
label='ДИ 95%') 
    plt.title(f'ETS-прогноз цены акции {security}') 
    plt.xlabel('Дата') 
    plt.ylabel('Цена') 
    plt.legend() 
    plt.grid(True) 
    plt.show() 
    logging.info(f"Прогноз ETS на {next_date.date()}: {y_hat:.2f}, 
ДИ95%=[{ci_lower:.2f}, {ci_upper:.2f}]") 
    return df, cfg, fit 
 
def time_series_cross_validation_ets(df, cfg, n_splits=5): 
    """Кросс-валидация ETS с временными окнами через TimeSeriesSplit.""" 
    trend, seasonal, sp = cfg 
    tscv = TimeSeriesSplit(n_splits=n_splits) 
    metrics = [] 
 
    for fold, (train_idx, test_idx) in enumerate(tscv.split(df), start=1): 
        train, test = df.iloc[train_idx], df.iloc[test_idx] 
        logging.info(f"Fold {fold}: Train {train.index[0].date()}–{train.index[
1].date()}, " 
                     f"Test {test.index[0].date()}–{test.index[-1].date()}") 
        history = list(train['price']) 
        preds = [] 
 
        for actual in test['price']: 
            model = ExponentialSmoothing(history, 
                                         trend=trend, 
                                         seasonal=seasonal, 
                                         seasonal_periods=sp, 
                                         initialization_method='estimated') 
            fit = model.fit(optimized=True) 
            f = fit.forecast(1) 
            y_pred = f.iloc[0] if hasattr(f, 'iloc') else f[0] 
            preds.append(y_pred) 
            history.append(actual) 
 
        y_true = test['price'].values 
        y_pred = np.array(preds) 
        rmse = np.sqrt(mean_squared_error(y_true, y_pred)) 
        mae = mean_absolute_error(y_true, y_pred) 
        mape = mean_absolute_percentage_error(y_true, y_pred) 
        r2 = r2_score(y_true, y_pred) 
 
        logging.info(f"Fold {fold} metrics → RMSE={rmse:.2f}, MAE={mae:.2f}, " 
                     f"MAPE={mape:.2f}%, R2={r2:.3f}") 
        plt.figure(figsize=(10,5)) 
        plt.plot(test.index, y_true, label='Реальные', marker='o') 
        plt.plot(test.index, y_pred, label='Прогноз', linestyle='--', marker='x') 
        plt.title(f'Fold {fold} ETS: Прогноз vs Факт') 
        plt.xlabel('Дата') 
        plt.ylabel('Цена, ₽') 
        plt.legend() 
        plt.grid(True) 
        plt.show() 
 
        metrics.append({'fold': fold, 'rmse': rmse, 'mae': mae, 'mape': mape, 
'r2': r2}) 
    avg = {k: np.mean([m[k] for m in metrics]) for k in ['rmse', 'mae', 'mape', 
'r2']} 

logging.info(f"CV ETS Average → RMSE={avg['rmse']:.2f}, MAE={avg['mae']:.2f}, 
" 
f"MAPE={avg['mape']:.2f}%, R2={avg['r2']:.3f}") 
return metrics, avg 
def evaluate_model_ets(df, cfg, test_size=0.2): 
# Оставляем для совместимости 
return time_series_cross_validation_ets(df, cfg, n_splits=int(1/test_size)) 
if __name__ == '__main__': 
df, cfg, fit = forecast_stock_price_ets() 
if df is not None and cfg is not None: 
# Кросс-валидация ETS 
cv_metrics, cv_avg = time_series_cross_validation_ets(df, cfg, n_splits=5) 