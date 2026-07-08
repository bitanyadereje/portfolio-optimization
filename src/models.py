import numpy as np
from pmdarima import auto_arima
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

def train_arima(train, **kwargs):
    """Train ARIMA with auto_arima. Returns fitted model."""
    model = auto_arima(
        train,
        start_p=1, start_q=1,
        max_p=5, max_q=5,
        seasonal=False,
        error_action='ignore',
        stepwise=True,
        **kwargs
    )
    return model

def create_sequences(data, window=60):
    """Create X,y sequences for LSTM."""
    X, y = [], []
    for i in range(window, len(data)):
        X.append(data[i-window:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

def train_lstm(train, window=60, epochs=30, batch_size=32):
    """
    Train LSTM model. Returns (model, scaler) where scaler was fitted on train.
    """
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train.values.reshape(-1, 1))
    
    X, y = create_sequences(train_scaled, window)
    X = X.reshape((X.shape[0], X.shape[1], 1))
    
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(window, 1)),
        Dropout(0.2),
        LSTM(50, return_sequences=False),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=0)
    
    return model, scaler

def lstm_roll_forecast(model, scaler, train_scaled, test_len, window=60):
    """
    Generate iterative rolling forecasts for LSTM.
    Returns unscaled predictions.
    """
    last_seq = train_scaled[-window:].flatten()
    pred_scaled = []
    for _ in range(test_len):
        pred = model.predict(np.array([last_seq[-window:]]), verbose=0)
        pred_scaled.append(pred[0, 0])
        last_seq = np.append(last_seq, pred)
    return scaler.inverse_transform(np.array(pred_scaled).reshape(-1, 1)).flatten()