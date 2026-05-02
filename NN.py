from kiwisolver import strength
from progettoPS import *
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from keras.models import Sequential
from keras.layers import Dense, Input, Dropout, LSTM, Reshape, LayerNormalization, Conv1D, BatchNormalization, Bidirectional, GlobalAveragePooling1D
from keras.optimizers import Adam , Nadam
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# COSTRUZIONE DEL DATASET BASATO SU PERCENT RETURNS
def build_dataset_from_returns(prices, lookback=20):
    """
    prices: Serie dei prezzi (Series o singola colonna)
    lookback: numero di ritorni percentuali usati come input
    """
    # Assicura 1D
    if isinstance(prices, pd.DataFrame):
        prices = prices.squeeze("columns")

    prices = pd.Series(prices).dropna()

    # ritorni percentuali
    returns = prices.pct_change().dropna().values  # shape (n-1,)

    X, y = [], []

    for i in range(lookback, len(returns)):
        window = returns[i - lookback : i]    # shape (lookback,)
        target = returns[i]                   # scalare
        X.append(window)                      # array in cui il singolo elemento è la finestra (array di array)
        y.append(target)                      # array di prezzi predetti, uno per ogni finestra

    # Converte in array numpy 2D e 1D  # numero prezzi= n_points, numero ritorni= n_points-1
    X = np.array(X, dtype=float)       # (n_points-1-lookback, lookback), ogni riga è una finestra di lunghezza lookback che fa previsione=target, numero di target coincide con numero righe
    y = np.array(y, dtype=float)       # (n_points-1-lookback, 1)
    return X, y.reshape(-1, 1)         # trasformo y riga in colonna

# COSTRUZIONE DATASET MULTIVARIATO PER LSTM
def build_multivariate_dataset(prices,
                               mom_windows=(3, 5, 10,20),
                               vol_windows=(5, 10,20), lookback=20):
    """
    Ritorna X shape (samples, lookback, n_features)
    e y shape (samples, 1)
    Features:
        ret
        momentum
        vol 
    """
        # 🔧 Fix: accetta anche singoli valori (es. mom_windows=5)
    if isinstance(mom_windows, int):
        mom_windows = (mom_windows,)
    if isinstance(vol_windows, int):
        vol_windows = (vol_windows,)

    if isinstance(prices, pd.DataFrame):
        prices = prices.squeeze("columns")

    prices = pd.Series(prices).dropna()
    returns = prices.pct_change().dropna()

    feat_df = pd.DataFrame(index=returns.index)
    feat_df["ret"] = returns

    # Momentum window(s)
    for w in mom_windows:
        feat_df[f"mom_{w}"] = returns.rolling(w).sum()

    # Volatility window(s)
    for w in vol_windows:
        feat_df[f"vol_{w}"] = returns.rolling(w).std()

    feat_df = feat_df.dropna()

    feature_values = feat_df.values
    ret_values = feat_df["ret"].values

    X, y = [], []

    for i in range(lookback, len(feature_values) - 1):
        X.append(feature_values[i - lookback:i])
        y.append(ret_values[i])

    return np.array(X, float), np.array(y, float).reshape(-1, 1)

def build_features_from_returns(ret_window, mom_windows=(3, 5, 10), vol_windows=(5, 10)):
    # Se l’utente passa un singolo valore (int), lo trasformo in tupla
    if isinstance(mom_windows, int):
        mom_windows = (mom_windows,)
    if isinstance(vol_windows, int):
        vol_windows = (vol_windows,)

    df = pd.DataFrame({"ret": ret_window})

    for w in mom_windows:
        df[f"mom_{w}"] = df["ret"].rolling(window=w).sum()

    for w in vol_windows:
        df[f"vol_{w}"] = df["ret"].rolling(window=w).std()

    df = df.fillna(0)

    return df.values

def FF(input_dim): # potenzia la rete SimpleFF con più layer e dropout
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(32, activation="relu"),
        Dropout(0.1),
        Dense(16, activation="relu"),
        Dropout(0.05),
        Dense(8, activation="relu"),
        Dropout(0.05),
        Dense(1)
    ])
    model.compile(optimizer=Adam(learning_rate=3e-4), loss="mse")
    return model

# MODELLI LSTM (architettura reti LSTM)
def LSTMv1(input_dim):
    model = Sequential([
    Input(shape=(input_dim,)),
    Reshape((input_dim, 1)),
    LSTM(32, return_sequences=False),
    LayerNormalization(),

    Dense(32, activation="relu"),
    Dropout(0.05),
    Dense(16, activation="relu"),
    Dropout(0.03),
    Dense(1)
])

    model.compile(optimizer=Adam(learning_rate=3e-4), loss="mse")
    return model

def LSTMv2(timesteps, n_features):

    model = Sequential([
        Input(shape=(timesteps, n_features)),

        # CONV1D FRONTEND (estrae pattern locali, riduce rumore)
        Conv1D(filters=32, kernel_size=3, padding="causal", activation="relu"),
        LayerNormalization(),

        LSTM(32, return_sequences=True),
        LayerNormalization(),

        # Pooling tipo “attention” semplice, compatibile con Sequential
        GlobalAveragePooling1D(),

        Dense(32, activation="relu"),
        Dropout(0.05),
        Dense(16, activation="relu"),
        Dropout(0.03),
        Dense(1)
    ])

    optimizer = Adam(learning_rate=3e-4, clipnorm=1.0)
    model.compile(optimizer=optimizer, loss="mse")

    return model

class MLAgent:
    def __init__(self, model, scaler, lookback):
        self.model = model
        self.scaler = scaler
        self.lookback = lookback
        self.prices = []
        self.predictions = []

    def decide(self, prev_price, curr_price, cash, shares):

        self.prices.append(curr_price)

        if len(self.prices) < self.lookback + 1:
            return ("hold", 0.0)

        window = np.array(self.prices[-(self.lookback + 1):])
        returns = np.diff(window) / window[:-1]
        X = returns.reshape(1, -1)

        X_s = self.scaler.transform(X)
        pred = self.model.predict(X_s, verbose=0)[0, 0]

        # salva predizione
        self.predictions.append(pred)

        # calcola max_return dinamico
        recent_preds = self.predictions[-200:]
        dynamic_max_return = np.percentile(np.abs(recent_preds), 90)

        # evita max_return troppo piccolo
        dynamic_max_return = max(dynamic_max_return, 1e-5)

        # calcolo della size dinamica
        size = pred / dynamic_max_return
        size = float(np.clip(size, -1, 1))

        if size > 0:
            return ("buy", size)
        elif size < 0:
            return ("sell", abs(size))
        else:
            return ("hold", 0.0)
  
class LSTMMultiAgent:
    def __init__(self, model, scaler, lookback,
                 mom_windows, vol_windows,
                 max_frac=1.0):
        
        self.model = model
        self.scaler = scaler
        self.lookback = lookback
        self.max_frac = max_frac
        self.ret_history = []
        self.predictions = []

        # gestisci finestre come tuple
        if isinstance(mom_windows, int):
            mom_windows = (mom_windows,)
        if isinstance(vol_windows, int):
            vol_windows = (vol_windows,)

        self.mom_windows = mom_windows
        self.vol_windows = vol_windows

    def decide(self, prev_price, curr_price, cash, shares):
        if prev_price <= 0:
            return ("hold", 0.0)

        # calcolo ritorno
        ret = (curr_price - prev_price) / prev_price
        self.ret_history.append(ret)

        # serve almeno lookback returns
        if len(self.ret_history) < self.lookback:
            return ("hold", 0.0)

        # costruisco la finestra di feature
        ret_window = np.array(self.ret_history[-self.lookback:], float)

        feat = build_features_from_returns(
            ret_window,
            mom_windows=self.mom_windows,
            vol_windows=self.vol_windows
        )

        # scalatura corretta
        X_scaled = self.scaler.transform(feat)
        n_features = X_scaled.shape[1]
        X_3d = X_scaled.reshape(1, self.lookback, n_features)

        # predizione
        pred = float(self.model.predict(X_3d, verbose=0)[0][0])
        self.predictions.append(pred)

        # max_return dinamico come MLAgent
        recent = self.predictions[-200:]
        dynamic_max_return = np.percentile(np.abs(recent), 90)
        dynamic_max_return = max(dynamic_max_return, 1e-5)

        # size analoga a MLAgent
        size = pred / dynamic_max_return
        size = float(np.clip(size, -self.max_frac, self.max_frac))

        # decisione
        if size > 0 and cash > 0:
            return ("buy", size)
        elif size < 0 and shares > 0:
            return ("sell", abs(size))
        else:
            return ("hold", 0.0)

    # TRAINING 

def train_ml_model(prices, lookback=20, train_ratio=0.8, epochs=20, model_name=None):
    """
    Ritorna:
        - modello allenato
        - scaler
        - X_test, y_test (per valutazione extra)
        - history (per analisi training)
    """
    # costruzione dataset 
    X, y = build_dataset_from_returns(prices, lookback)

    # split train/test senza shuffle
    split = int(len(X) * train_ratio)

    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # normalizzazione 
    scaler = StandardScaler()
    scaler.fit(X_train)

    X_train_s = scaler.transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # costruzione del modello 
    if model_name is None:
        model_name = FF

    model = model_name(input_dim=lookback)

    # training con validation, history contiene indicatori per validazione modello (funzioni loss)
    history = model.fit(
        X_train_s, y_train, # della serie storica
        epochs=epochs,
        batch_size=16,
        validation_data=(X_test_s, y_test), # della serie storica
        verbose=1
    )

    return model, scaler, X_test, y_test, history # modello allenato e X_test, y_test della serie storica

def train_lstm_v2_multivariate(prices, mom_windows=(3, 5, 10, 20), vol_windows=(5, 10, 20), lookback=20, train_ratio=0.8, epochs=30):
    # Costruisco dataset multivariato: X shape = (samples, lookback, 6)
    X, y = build_multivariate_dataset(prices, mom_windows=mom_windows, vol_windows=vol_windows, lookback=lookback)

    samples, timesteps, features = X.shape

    # =======================================
    # NORMALIZZAZIONE CORRETTA (per-feature)
    # =======================================
    scaler = StandardScaler()

    # trasformo (samples, timesteps, features) → (samples*timesteps, features)
    X_long = X.reshape(-1, features)

    # fit scaler e trasformazione
    X_scaled_long = scaler.fit_transform(X_long)

    # ricostruisco la sequenza
    X_scaled = X_scaled_long.reshape(samples, timesteps, features)

    # ===============================
    # TRAIN / TEST split
    # ===============================
    split = int(samples * train_ratio)
    X_train, X_test = X_scaled[:split], X_scaled[split:]
    y_train, y_test = y[:split], y[split:]

    # ===============================
    # COSTRUZIONE DEL MODELLO
    # ===============================
    model = LSTMv2(timesteps=lookback, n_features=features)

    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=16,
        validation_data=(X_test, y_test),
        verbose=1
    )

    return model, scaler, X_test, y_test, history

def plot_training_history(history, name, mse=None):
    plt.figure(figsize=(8,5))
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title(f"Training Performance - {name}")
    if mse is not None:
        plt.text(
            0.75, 0.2,
            f"MSE = {mse:.2e}",
            transform=plt.gca().transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round", edgecolor="lightgray", facecolor="white", alpha=0.8)
        )
    plt.xlabel("Epochs")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_predictions(y_test, y_pred, name, n=200):
    plt.figure(figsize=(10,5))
    plt.plot(y_test[:n], label="True Returns")
    plt.plot(y_pred[:n], label="Predicted Returns")
    plt.title(f"True vs Predicted Returns - {name}")
    plt.legend()
    plt.grid(True)
    plt.show()

def evaluate_model(model, scaler, X_test, y_test, name):
    X_test_s = scaler.transform(X_test)
    y_pred = model.predict(X_test_s).flatten()

    mse = mean_squared_error(y_test.flatten(), y_pred)
    mae = mean_absolute_error(y_test.flatten(), y_pred)

    print(f"\n--- ML Model Test Performance - {name} ---")
    print(f"Test MSE: {mse:.6f}")
    print(f"Test MAE: {mae:.6f}")

    return y_pred

def validation_ml_model(model, scaler, X_test, y_test, history, name):
    y_pred = evaluate_model(model, scaler, X_test, y_test, name)
    mse = mean_squared_error(y_test.flatten(), y_pred)
    plot_training_history(history, name, mse=mse) 
    plot_predictions(y_test, y_pred, name)

def validation_lstm_v2_multivariate(model, scaler, X_test, y_test, history, name="LSTMv2"):
    # --- PLOT LOSS ---
    plt.figure(figsize=(8,5))
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title(f"Training Performance - {name}")
    y_pred = model.predict(X_test).flatten()
    mse = mean_squared_error(y_test.flatten(), y_pred)
    plt.text(
        0.7, 0.2,
        f"MSE = {mse:.2e}",
        transform=plt.gca().transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round", edgecolor="lightgray", facecolor="white", alpha=0.8)
        )
    plt.xlabel("Epochs")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.grid(True)
    plt.show()

    mae = mean_absolute_error(y_test.flatten(), y_pred)

    print(f"\n--- LSTMv2 Multivariate Test Performance ---")
    print(f"Test MSE: {mse:.6f}")
    print(f"Test MAE: {mae:.6f}")

    n = min(200, len(y_test))
    plt.figure(figsize=(10,5))
    plt.plot(y_test[:n], label="True Returns")
    plt.plot(y_pred[:n], label="Predicted Returns")
    plt.title(f"True vs Predicted Returns - {name}")
    plt.legend()
    plt.grid(True)
    plt.show()

    return y_pred

if __name__ == "__main__":
    ticker = 'PENN'
    interval = '1wk'
    n_points = 1000
    fee_perc = 0.001
    end_date = dt.datetime(2025, 11, 14, 14, 0)

    lookback = 30 
    train_ratio=0.8
    mom_windows=(10,20,30)
    vol_windows=(10,20,30)

    agents = {
        "BuyAndHoldAgent": BuyAndHoldAgent(),
        #"TrendAgent": TrendAgent()
        }
    
    # scarico dati
    prices = download_last_n(ticker, end_date, interval, n_points)
    initial_cash = prices.iloc[0].item() * 10

    color_map = {
        "BuyAndHoldAgent":            "#4E4E4E",
        "RandomAgent":                "",
        "TrendAgent":                 "#E98F2A",
        "DynamicFractionAgent":       "#1F77B4",
        "MeanReversionAgent":         "#2CA02C",
        "MomentumAgent":              "#D62728",
        "VolAgent":                   "#05B8CC",
        "VolTrendAgent":              "#9467BD",
        #"LossAversionAgent":           "#FFD700", # giallo
        #"BreakoutAgent":               "#8D6613", # marrone
        #"DispositionEffectAgent":      "black"
        "FF":                         "#FF8CC6",
        "LSTMv1":                     "#F05A8A",
        "LSTMv2":                     "#C23C6B"
        }

    models={
        "FF": FF,
        "LSTMv1": LSTMv1,
    }

    for name, model_func in models.items():
        # training modello
        model, scaler, X_test, y_test, history = train_ml_model(prices, lookback=lookback, train_ratio=train_ratio, epochs=30, model_name=model_func)
        
        # previsione modello + azione agente 
        ml_agent=MLAgent(model=model, scaler=scaler, lookback=lookback)
        # validazione modello, che non può essere fatta solo sulla base dell'andamento del portafoglio e quindi della capicità predittiva del modello sui ritorni
        #validation_ml_model(model, scaler, X_test, y_test, history, name)
        agents[name]=ml_agent # inserisco dentro dizionario agenti per backtest

    # alleno modello LSMT multivariato
    model_mv, scaler_mv, X_test_mv, y_test_mv, hist_mv = train_lstm_v2_multivariate(prices, mom_windows=mom_windows, vol_windows=vol_windows, lookback=lookback, train_ratio=train_ratio, epochs=30)
    
    # validazione modello multivariato
    #validation_lstm_v2_multivariate(model_mv, scaler_mv, X_test_mv, y_test_mv, hist_mv, name="LSTMv2")
    # aggiungo al mio dizionario l'agente multivariato con la stessa logica di MLAgent
    agents["LSTMv2"] = LSTMMultiAgent(model=model_mv, scaler=scaler_mv, lookback=lookback, mom_windows=mom_windows, vol_windows=vol_windows)

    # determino i dati del test
    usable_len = len(prices) - lookback # S1, S2...S20 | S21...S100
    n_train = int(usable_len * train_ratio) # S1, S2...S20 | [S21...S84][S85...S100] --> lookback | [train, fanno da target per il training][test]
    n_test = usable_len - n_train
    # estraggo solo la parte di test + il lookback storico necessario
    test_prices = prices.iloc[-(n_test + lookback):] # S(85-20)...S84 | [S85...S100] --> ho bisogno del lookback per predire finestra di testing, lookback sono prezzi target del training su cui MLAgent fa 'hold'

    # backtest solo sui dati di test
    bt_test = backtest(test_prices, agents, initial_cash, fee_perc)
    # confronto dei vari agenti sui dati di test
    plot_portfolios(color_map, bt_test, ticker, interval, fee_perc)