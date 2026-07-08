import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.stattools import adfuller

def compute_metrics(y_true, y_pred):
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100 if np.any(mask) else np.nan
    return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape}

def adf_test(series, name):
    series_clean = series.dropna().values.flatten()
    result = adfuller(series_clean)
    return {'name': name, 'adf': result[0], 'p': result[1], 'status': 'Stationary' if result[1] < 0.05 else 'Non-Stationary'}