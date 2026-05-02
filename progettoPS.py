import numpy as np
from numpy import tanh
import matplotlib.pyplot as plt
import yfinance as yf
import pandas as pd
import datetime as dt
from datetime import datetime, timedelta
import random
import statistics
import math
import os

def download_last_n(ticker, end_date, interval='1d', n_points=500):

    # determina il delta tempo
    if interval.endswith('m'):
        minutes = int(interval.replace('m',''))
        base_delta = timedelta(minutes=minutes * n_points)
    elif interval.endswith('h'):
        hours = int(interval.replace('h',''))
        base_delta = timedelta(hours=hours * n_points)
    elif interval.endswith('d'):
        days = int(interval.replace('d',''))
        base_delta = timedelta(days=days * n_points)
    elif interval.endswith('wk'):
        weeks = int(interval.replace('wk',''))
        base_delta = timedelta(weeks=weeks * n_points)
    else:
        raise ValueError(
            f"Granularità non definita: '{interval}' non supportata.\n"
            "Scegliere tra:\n"
            " - Minuti: '1m','2m','5m','15m'\n"
            " - Ore:'1h'\n"
            " - Giorni: '1d'\n"
            " - Settimane: '1wk'\n"
        )
    
    # tentativi successivi per raccogliere dati sufficienti 
    multiplier = 1 # parto con una finestra piccola
    while True:

        start_date = end_date - base_delta * multiplier

        data = yf.download(
            ticker,
            start=start_date,
            end=end_date,
            interval=interval,
            auto_adjust=True,
            progress=False
        )

        # se abbiamo dati, prova a prendere gli ultimi n_points
        if not data.empty and "Close" in data:

            filtered = data["Close"].dropna().tail(n_points)

            if filtered.shape[0] == n_points:
                return filtered  # SUCCESSO

        # altrimenti allarga ancora la finestra
        multiplier += 10  # cresce velocemente

        # limite di sicurezza
        if multiplier > 60:
            raise RuntimeError("Impossibile trovare dati sufficienti.")

class BuyAndHoldAgent:
    """
    Compra tutto al primo tick e poi tiene per sempre, prezzo azienda normalizzato a initial_cash, è il nostro benchmark
    """
    def __init__(self):
        self.has_bought = False

    def decide(self, prev_price, curr_price, cash, shares):
        # se non ha ancora comprato, compra tutto
        if not self.has_bought:
            if cash > 0:
                self.has_bought = True
                return ('buy', 1.0)   # compra il 100% possibile
            else:
                self.has_bought = True
                return ('hold', 0.0)

        # dopo il primo buy → sempre HOLD
        return ('hold', 0.0)

class RandomAgent:
    """
    Agente random puro:
    - sceglie random BUY / SELL / HOLD
    - frazione random
    - se non può comprare/vendere → HOLD
    """
    def __init__(self, max_buy=1, max_sell=1):
        self.max_buy = max_buy
        self.max_sell = max_sell

    def decide(self, prev_price, curr_price, cash, shares):
        action = random.choice(["buy", "sell", "hold"])

        # BUY
        if action == "buy":
            if cash <= 0:
                return ("hold", 0.0)
            frac = random.uniform(0, self.max_buy)
            return ("buy", frac)

        # SELL
        if action == "sell":
            if shares <= 0:
                return ("hold", 0.0)
            frac = random.uniform(0, self.max_sell)
            return ("sell", frac)

        # HOLD
        return ("hold", 0.0)

class TrendAgent:
    """
    Agente semplicissimo:
    - se prezzo(t) > prezzo(t-1) => compra tutto (se può)
    - se prezzo(t) < prezzo(t-1) => vendi tutto (se può)
    - altrimenti => hold
    """
    def decide(self, prev_price, curr_price, cash, shares):
        if curr_price > prev_price: # trend up
            if cash > 0:
                return ('buy', 1.0) # compro azioni
            else:
                return ('hold', 0.0)
        elif curr_price < prev_price: # trend down
            if shares > 0:
                return ('sell', 1.0) # vendo azioni
            else:
                return ('hold', 0.0)
        else:
            return ('hold', 0.0)
        
class DynamicFractionAgent:
    """
    Agente che compra/vende frazioni in base alla forza del trend,
    MA solo se può farlo (se ha cash o se ha shares sufficienti)
    """
    def __init__(self, max_buy=0.5, max_sell=0.5, scale=10):
        self.max_buy = max_buy
        self.max_sell = max_sell
        self.scale = scale

    def decide(self, prev_price, curr_price, cash, shares):
        change = (curr_price - prev_price) / prev_price 

        if change > 0:
            frac = min(self.max_buy, change * self.scale) 
            return ('buy', frac)
        elif change < 0:
            frac = min(self.max_sell, -change * self.scale) 
            return ('sell', frac)
        else:
            return ('hold', 0.0)

class MeanReversionAgent:
    """
    Agente mean-reversion:
    - mantiene una finestra degli ultimi N prezzi
    - se il prezzo è molto sopra la media recente -> vende (visione ribassista)
    - se il prezzo è molto sotto la media recente -> compra (visione rialzista)
    """
    def __init__(self, lookback=30, threshold=0.02, max_buy=0.5, max_sell=0.5):
        self.lookback = lookback        # numero di punti per la media
        self.threshold = threshold      # deviazione relativa (2% di default)
        self.max_buy = max_buy          # frazione max di cash che può usare
        self.max_sell = max_sell        # frazione max di shares che può vendere
        self.window = []                # finestra di prezzi passati

    def decide(self, prev_price, curr_price, cash, shares):
        # finestra mobile di prezzi passati
        self.window.append(prev_price) # storia di prezzi passati, fino a t-1
        if len(self.window) > self.lookback: # se la lista supera la lunghezza massima (lookback), elimino elemento più vecchio (pop(0)).
            self.window.pop(0)

        # finché non ho abbastanza storia non opero
        if len(self.window) < self.lookback:
            return ('hold', 0.0)

        # calcolo media prezzi finestra
        ma = sum(self.window) / len(self.window)
        deviation = (curr_price - ma) / ma

        abs_dev = abs(deviation)

        # se supera la soglia, prezzo corrente troppo alto o troppo basso rispetto alla media -> si attiva strategia e calcolo forza del segnale
        if abs_dev > self.threshold:

            # forza del movimento rispetto alla soglia
            strength = (abs_dev - self.threshold) / self.threshold

            # limito la forza a 1
            strength = min(1.0, strength)

            if deviation > 0 and shares > 0: # prezzo troppo alto -> vendi
                frac = strength * self.max_sell
                return ("sell", frac)

            elif deviation < 0 and cash > 0: # prezzo troppo basso -> compra
                frac = strength * self.max_buy
                return ("buy", frac)

        return ("hold", 0.0)
    
class MomentumAgent:
    """
    Momentum Agent con threshold dinamica = volatilità della finestra dei rendimenti.
    L'agente compra/vende solo se il momentum medio supera la volatilità recente.
    """

    def __init__(self, lookback=30, max_buy=0.5, max_sell=0.5):
        self.lookback = lookback
        self.max_buy = max_buy
        self.max_sell = max_sell
        self.returns_window = []  # finestra dei rendimenti recenti

    def decide(self, prev_price, curr_price, cash, shares):

        # 1) rendimento semplice
        ret = math.log(curr_price / prev_price)
        self.returns_window.append(ret)

        # mantieni lunghezza della finestra
        if len(self.returns_window) > self.lookback:
            self.returns_window.pop(0)

        # finché non ho abbastanza dati, non opero
        if len(self.returns_window) < self.lookback:
            return ("hold", 0.0)

        # 2) MOMENTUM = media dei rendimenti
        avg_momentum = np.mean(self.returns_window)

        # 3) THRESHOLD = volatilità dei rendimenti nella finestra
        sigma = np.std(self.returns_window, ddof=1)

        # se la volatilità è zero → mercato piatto → no trade
        if sigma == 0:
            return ("hold", 0.0)
        
        threshold = sigma*0.1

        # 4) Se il momentum medio non supera la volatilità → rumore
        if abs(avg_momentum) < threshold:
            return ("hold", 0.0) 

        # 5) Forza del segnale (quanto supera la volatilità)
        strength = (abs(avg_momentum) - threshold) / threshold
        strength = min(1.0, max(0.0, strength))

        # 6) Direzione del trade
        if avg_momentum > 0 and cash > 0:
            frac = strength * self.max_buy
            return ("buy", frac)

        if avg_momentum < 0 and shares > 0:
            frac = strength * self.max_sell
            return ("sell", frac)

        return ("hold", 0.0)

class VolAgent: # reagisce agli spike di volatilità locali
    """
    Volatility Agent (versione semplice):
    - Usa log-return
    - Usa volatilità rolling (std dei log-return in finestra)
    - Z-score = (ret - mean) / std
    - BUY se z < -k (panic drop)
    - SELL se z > +k (spike)
    """
    def __init__(self, lookback=30, k=3, max_buy=0.5, max_sell=0.5):
        self.lookback = lookback
        self.k = k
        self.max_buy = max_buy
        self.max_sell = max_sell
        self.returns_window = []

    def decide(self, prev_price, curr_price, cash, shares):

        # calcolo log-return
        ret = math.log(curr_price / prev_price)

        # aggiorno finestra
        self.returns_window.append(ret)
        if len(self.returns_window) > self.lookback:
            self.returns_window.pop(0)

        # finché non ho abbastanza dati, non opero
        if len(self.returns_window) < self.lookback:
            return ("hold", 0.0)

        mu = np.mean(self.returns_window)
        sigma = np.std(self.returns_window, ddof=1)

        # se la volatilità è troppo bassa, non faccio nulla
        if sigma == 0:
            return ("hold", 0.0)

        # z-score
        z = (ret - mu) / sigma
        abs_z = abs(z)

        # nessun segnale se non supera k * sigma
        if abs_z < self.k:
            return ("hold", 0.0)

        # forza del segnale
        strength = (abs_z - self.k) / self.k
        strength = min(1.0, strength)

        # se spike UP: vendo (mean reversion)
        if z > 0 and shares > 0:
            frac = strength * self.max_sell
            return ("sell", frac)

        # se spike DOWN: compro (mean reversion)
        if z < 0 and cash > 0:
            frac = strength * self.max_buy
            return ("buy", frac)

        return ("hold", 0.0)

class VolTrendAgent:
    """
    CTA-style migliorato:
    - trend = media log-return
    - vol = std log-return
    - signal = trend/vol
    """

    def __init__(self, lookback=30, vol_floor=1e-6,
                 max_buy=0.5, max_sell=0.5, leverage=1):
        self.lookback = lookback
        self.vol_floor = vol_floor
        self.max_buy = max_buy
        self.max_sell = max_sell
        self.leverage = leverage
        self.rets = []

    def decide(self, prev_price, curr_price, cash, shares):

        r = math.log(curr_price / prev_price)
        self.rets.append(r)
        if len(self.rets) > self.lookback:
            self.rets.pop(0)

        if len(self.rets) < self.lookback:
            return ("hold", 0.0)

        mu = np.mean(self.rets)
        vol = np.std(self.rets, ddof=1)

        if abs(mu) < 0.1*vol:
            return ("hold", 0.0) 

        signal = self.leverage * (mu / vol)
    
        if signal > 0 and cash > 0:
            return ("buy", min(self.max_buy, signal))
            

        if signal < 0 and shares > 0:
            return ("sell", min(self.max_sell, -signal))

        return ("hold", 0.0)
    
class LossAversionAgent:
    """
    Loss Aversion Agent:
    - segue un semplice momentum sui log-return
    - MA la dimensione della posizione è modulata dalla loss aversion:
        * se il portafoglio ha perso -> le perdite "pesano" di più (fattore lambda_loss)
        * dopo perdite percepite grandi -> diventa più risk-off (riduce frazioni di trade)
        * dopo guadagni -> più risk-on (aumenta le frazioni)
    """

    def __init__(self, lookback=20, threshold=0.0005,
                 max_buy=0.5, max_sell=0.5,
                 lambda_loss=2.0,    # quanto le perdite pesano in più dei guadagni
                 alpha=5.0,          # sensibilità del risk multiplier ai guadagni/perdite
                 risk_min=0.2, risk_max=2.0):
        self.lookback = lookback
        self.threshold = threshold
        self.max_buy = max_buy
        self.max_sell = max_sell

        self.lambda_loss = lambda_loss
        self.alpha = alpha
        self.risk_min = risk_min
        self.risk_max = risk_max

        self.rets = []            # log-return per il momentum
        self.prev_wealth = None   # valore portafoglio precedente
        self.risk_mult = 1.0      # moltiplicatore di rischio (dinamico)

    def decide(self, prev_price, curr_price, cash, shares):

        # 1) log-return per momentum
        r = math.log(curr_price / prev_price)
        self.rets.append(r)
        if len(self.rets) > self.lookback:
            self.rets.pop(0)

        # 2) aggiorno wealth e "emozione" (loss aversion)
        wealth = cash + shares * curr_price

        if self.prev_wealth is not None and self.prev_wealth > 0:
            g = (wealth - self.prev_wealth) / self.prev_wealth  # rendimento portafoglio

            # valore "psicologico" del guadagno/perdita (prospect theory style)
            if g >= 0:
                v = g
            else:
                v = self.lambda_loss * g  # le perdite contano di più

            # aggiorno moltiplicatore di rischio
            self.risk_mult = 1.0 + self.alpha * v
            # limito a [risk_min, risk_max]
            self.risk_mult = max(self.risk_min, min(self.risk_max, self.risk_mult))

        # salvo wealth per prossimo step
        self.prev_wealth = wealth

        # finché non ho abbastanza storia per il momentum, non opero
        if len(self.rets) < self.lookback:
            return ("hold", 0.0)

        # 3) momentum medio
        mu = np.mean(self.rets)

        if abs(mu) < self.threshold:
            return ("hold", 0.0)

        # forza base del segnale rispetto alla soglia
        strength = (abs(mu) - self.threshold) / self.threshold
        strength = min(1.0, strength)

        # applico moltiplicatore di rischio
        strength *= self.risk_mult

        # 4) decisione direzionale tipo MomentumAgent
        if mu > 0 and cash > 0:  # trend up
            frac = min(self.max_buy, strength)
            return ("buy", frac)

        if mu < 0 and shares > 0:  # trend down
            frac = min(self.max_sell, strength)
            return ("sell", frac)

        return ("hold", 0.0)
    
class BreakoutAgent:
    """
    Breakout / Turtle Trading Agent
    --------------------------------
    Logica:
    - BUY se il prezzo corrente rompe il MASSIMO degli ultimi N periodi.
    - SELL se il prezzo corrente rompe il MINIMO degli ultimi N periodi.
    - Altrimenti HOLD.

    Questo è un trend-following basato su livelli, NON sui rendimenti,
    quindi è molto diverso da Momentum e VolTrend.
    """

    def __init__(self, lookback=20, max_buy=0.5, max_sell=0.5):
        self.lookback = lookback
        self.max_buy = max_buy
        self.max_sell = max_sell
        self.window = []  # finestra degli ultimi prezzi

    def decide(self, prev_price, curr_price, cash, shares):

        # aggiorno finestra
        self.window.append(prev_price)
        if len(self.window) > self.lookback:
            self.window.pop(0)

        # se non ho abbastanza dati → no trade
        if len(self.window) < self.lookback:
            return ("hold", 0.0)

        # livelli breakout
        highest = max(self.window)
        lowest  = min(self.window)

        # BUY breakout
        if curr_price > highest and cash > 0:
            return ("buy", self.max_buy)

        # SELL breakdown
        if curr_price < lowest and shares > 0:
            return ("sell", self.max_sell)

        # nessun segnale
        return ("hold", 0.0)
    
class DispositionEffectAgent:
    """
    Disposition Effect Agent:
    - vende troppo presto quando è in guadagno (fretta di incassare)
    - evita di vendere quando è in perdita (può perfino mediare al ribasso) (spera in rialzo)
    """

    def __init__(self, gain_threshold=0.05, loss_threshold=0.05,
                 max_buy=0.3, max_sell=0.5):

        self.gain_threshold = gain_threshold
        self.loss_threshold = loss_threshold
        self.max_buy = max_buy
        self.max_sell = max_sell
        self.last_buy_price = None  # ancoraggio psicologico

    def decide(self, prev_price, curr_price, cash, shares):

        # primo acquisto (apre posizione quando sale)
        if shares == 0:
            if curr_price > prev_price and cash > 0:
                self.last_buy_price = curr_price
                return ("buy", self.max_buy)
            return ("hold", 0.0)

        # calcolo gain/loss relativo
        if self.last_buy_price is None:
            self.last_buy_price = prev_price # ricordo ultimo prezzo a cui ho comprato

        change = (curr_price - self.last_buy_price) / self.last_buy_price

        # caso WINNER → vendo subito
        if change >= self.gain_threshold:
            strength = min(1.0, (change - self.gain_threshold) / self.gain_threshold)
            return ("sell", strength * self.max_sell)

        # caso LOSER → NON vendo, anzi compro (averaging down)
        if change <= -self.loss_threshold and cash > 0:
            strength = min(1.0, ((-change) - self.loss_threshold) / self.loss_threshold)
            # aggiorno prezzo di carico
            self.last_buy_price = curr_price
            return ("buy", strength * self.max_buy)

        # altrimenti hold
        return ("hold", 0.0)

def backtest_single_agent(prices, agent, initial_cash=10_000, fee_perc=0.0):
    cash = initial_cash
    shares = 0

    portfolio_values = []
    cash_history = []
    shares_history = []
    actions = []
    time_list=[]
    prices_list=[]
    
    for t in range(1, len(prices)):
        prev_price = prices.iloc[t-1].item()
        curr_price = prices.iloc[t].item()
        date = prices.index[t] 

        action, frac = agent.decide(prev_price, curr_price, cash, shares)
        frac = max(0.0, min(frac, 1.0))  # clamp 0..1

        # BUY
        if action == 'buy' and cash > 0:
            
            budget = cash * frac
            qty = int(budget / curr_price)

            if qty > 0:
                cost = qty * curr_price
                fee = cost * fee_perc
                total_cost = cost + fee

                if total_cost <= cash:
                    cash -= total_cost
                    shares += qty
            # se qty = 0 → semplicemente non compra
            # NON cambia l'azione

        # SELL
        elif action == 'sell' and shares > 0:
            
            qty = int(shares * frac)

            if qty > 0:
                proceeds = qty * curr_price
                fee = proceeds * fee_perc
                cash += (proceeds - fee)
                shares -= qty
            # se qty = 0 → non vende
            # NON cambia l'azione

        # calcolo valore portafoglio
        total_value = cash + shares * curr_price

        portfolio_values.append(total_value)
        cash_history.append(cash)
        shares_history.append(shares)
        actions.append(f"{action} {frac:.2f}")
        time_list.append(date)
        prices_list.append(curr_price)
    
    # dizionario(nome + oggetto), stampa risultati
    return {
        'Price': prices_list,
        'Time': time_list,
        'PortfolioValue': portfolio_values,
        'Cash': cash_history,
        'Shares': shares_history,
        'Action': actions
    }

def backtest(prices, agents, initial_cash=10_000, fee_perc=0.0): # gli diamo dati Yahoo Finance e  sputa fuori storico valori rispetto a strategia agent usata
    results = {}
    for name, agent in agents.items(): 
        print(f"\n--- Backtest per agente: {name} ---")
        result = backtest_single_agent(prices, agent, initial_cash, fee_perc)
        strategy_return = (result['PortfolioValue'][-1] - initial_cash) / initial_cash * 100
        print(f"Valore iniziale portafoglio:        {initial_cash}")
        print(f"Valore finale portafoglio:          {result['PortfolioValue'][-1]}")
        print(f"Strategy return:                    {strategy_return:.2f}%")
        # salvo i risultati sotto il nome dell'agente
        results[name] = result # per ogni agente salva lista risultati, dizionario di dizionari

    return results 

def plot_price(color_map, ticker, prices, interval,save_mode="show"):
    """
    Plot semplice del prezzo dell'azione nel tempo.
    - Colori tutti neri
    - Font più grande
    - Nessuna etichetta 'Tempo'
    - Nessun titolo
    - Legenda contiene la granularità
    """
    fig, ax = plt.subplots(figsize=(10,5))

    # plot linea prezzo
    ax.plot(
        prices.index,
        prices.values,
        color="darkslategray",
        linewidth=1.5
    )

    ax.set_title(
        f"{ticker}",
        fontsize=14,
        color="black"
    )
    
    ax.text(0.04, 0.83,f"Δt = {interval}\nn = {n_points} \n{end_date}",
            transform=ax.transAxes, fontsize=11, color="black", 
            bbox=dict(facecolor="white", boxstyle="round,pad=0.3", edgecolor=(0, 0, 0, 0.2)))
   
    # etichetta asse Y
    ax.set_ylabel(f"Price (USD)", fontsize=12, color='black')

    # etichetta asse X
    ax.set_xlabel("")

    # tick (numeri su assi)
    ax.tick_params(axis='both', labelsize=11, colors='black')

    # grid leggera
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    # ------------------------------------------------------------
    # SALVATAGGIO
    # ------------------------------------------------------------
    if save_mode in ("save", "both"):

        # cartella base (modifica questa path a tuo piacere)
        base_dir = r"C:\Users\mmont\Desktop\ProblemSolving\plot"

        # struttura della directory: base / ticker / interval
        save_dir = os.path.join(base_dir, ticker, interval)

        # crea cartelle se non ci sono
        os.makedirs(save_dir, exist_ok=True)

        # nome file
        save_fname = "azioni.png"
        save_path = os.path.join(save_dir, save_fname)

        # salva immagine
        plt.savefig(save_path, format="png", bbox_inches="tight")
        print(f"[INFO] Figura salvata in: {save_path}")

    # ------------------------------------------------------------
    # SHOW
    # ------------------------------------------------------------
    if save_mode in ("show", "both"):
        plt.show()
    else:
        plt.close()

def plot_volatility(color_map, prices, window=20, save_mode="show"):
    """
    Plot della volatilità rolling (std dei log-returns) su finestra 'window'.
    prices: Serie pandas dei prezzi (in ordine temporale)
    window: ampiezza della finestra rolling (default 20)
    """

    # Assicura Serie 1D
    if isinstance(prices, pd.DataFrame):
        prices = prices.squeeze("columns")

    # log-return
    logret = np.log(prices / prices.shift(1)).dropna()

    # volatilità rolling (deviazione standard)
    rolling_vol = logret.rolling(window).std()

    fig, ax = plt.subplots(figsize=(10,5))

    ax.plot(
        rolling_vol.index,
        rolling_vol.values,
        color="purple",
        linewidth=1.5,
        label=f"Rolling Volatility ({window})"
    )

    ax.set_title("Rolling Volatility", fontsize=14)
    ax.set_ylabel("Volatility", fontsize=12)
    ax.set_xlabel("")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11)

    plt.tight_layout()

    # SALVATAGGIO / SHOW
    if save_mode in ("save", "both"):
        base_dir = r"C:\Users\mmont\Desktop\ProblemSolving\plot"
        save_dir = os.path.join(base_dir, "volatility_plots")
        os.makedirs(save_dir, exist_ok=True)

        save_path = os.path.join(save_dir, "volatility.png")
        plt.savefig(save_path, format="png", bbox_inches="tight")
        print(f"[INFO] Figura salvata in: {save_path}")

    if save_mode in ("show", "both"):
        plt.show()
    else:
        plt.close()

def plot_portfolios(color_map, backtest_results, ticker, interval, fee_perc):
    fig, ax = plt.subplots(figsize=(10,5))

    for name, res in backtest_results.items():

        if name == "RandomAgent": # ho tolto plot di RandomAgent
            continue
        
        ax.plot(
            res['Time'],
            res['PortfolioValue'],
            linewidth=1.5,
            color=color_map[name],
            label=name
        )

    ax.set_title(
        f"{ticker}",
        fontsize=14,
        color="black"
    )

    # voce extra 
    ax.plot([], [], ' ', 
            label=f"Δt= {interval}\nfee= {fee_perc*100:.2f}%")

    ax.set_ylabel("Portfolio Value (USD)", fontsize=12, color='black')
    ax.set_xlabel("")
    ax.tick_params(axis='both', labelsize=11, colors='black')
    ax.legend(fontsize=11, loc="upper left")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

def plot_excess_returns(color_map, backtest_results, ticker, interval, fee_perc,
                        reference="BuyAndHoldAgent"):

    if reference not in backtest_results:
        raise ValueError(f"La strategia '{reference}' non esiste nei risultati.")

    ref_values = np.array(backtest_results[reference]['PortfolioValue'])
    time_axis = backtest_results[reference]['Time']

    fig, ax = plt.subplots(figsize=(10,5))

    for name, res in backtest_results.items():
        # se confronto contro BuyAndHold → NON mostrare RandomAgent
        if reference == "BuyAndHoldAgent" and name == "RandomAgent":
            continue
        # se confronto contro RandomAgent → NON mostrare BuyAndHoldAgent
        if reference == "RandomAgent" and name == "BuyAndHoldAgent":
            continue
        # non mostrare la strategia di riferimento, ovviamente
        if name == reference:
            continue 

        excess = np.array(res['PortfolioValue']) - ref_values

        ax.plot(
            time_axis,
            excess,
            linewidth=1.5,
            color=color_map[name],  
            label=name
        )

    ax.set_title(
        f"{ticker}",
        fontsize=14,
        color="black"
    )

    # voce extra
    ax.plot([], [], ' ', 
            label=f"{ticker}\nΔt= {interval}\nfee= {fee_perc*100:.2f}%")

    ax.set_title(f"Excess Portfolio Value (Strategy - {reference})", fontsize=12)
    ax.axhline(0, color='black', linestyle='--', linewidth=1)
    ax.set_ylabel("Portfolio Value Difference (USD)", fontsize=12, color='black')
    ax.set_xlabel("")
    ax.tick_params(axis='both', labelsize=11, colors='black')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

def plot_trend_ratio_gld(end_date, n_points=1000, lookback=30):
    """
    Calcola e plotta |mu|/sigma per GLD sia per dati giornalieri (1d)
    sia per dati settimanali (1wk), usando finestre mobili di 30 punti.
    """

    intervals = ["1d", "1wk"]
    trend_ratios = {}

    for interval in intervals:
        # scarica dati GLD
        prices = download_last_n("GLD", end_date, interval, n_points)

        # calcolo log-return
        logret = np.log(prices / prices.shift(1)).dropna()

        # rolling mu e sigma
        mu = logret.rolling(lookback).mean()
        sigma = logret.rolling(lookback).std()

        # trend ratio |mu|/sigma
        tr = (np.abs(mu) / sigma).dropna()
        trend_ratios[interval] = tr

    # --- Plot ---
    plt.figure(figsize=(12,5))
    
    plt.plot(trend_ratios["1d"], label="Δt = 1d", alpha=0.8)
    plt.plot(trend_ratios["1wk"], label="Δt = 1wk", alpha=0.8)

    plt.title("GLD Trend Ratio —  1d vs 1wk")
    plt.ylabel("|μ|/σ")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

def classify_market(prices):

    # Se è DataFrame -> estrai la colonna
    if isinstance(prices, pd.DataFrame):
        if prices.shape[1] != 1:
            raise ValueError("prices deve avere una sola colonna")
        prices = prices.squeeze("columns")

    # Se è array numpy 2D -> schiaccialo
    if isinstance(prices, np.ndarray):
        if prices.ndim == 2 and prices.shape[1] == 1:
            prices = prices.ravel()   # diventa shape (n,)
        prices = pd.Series(prices)

    # Assicura Serie 1D
    prices = pd.Series(prices).dropna()

    # log returns
    returns = np.log(prices / prices.shift(1)).dropna()

    if len(returns) == 0:
        return {
            "mu": 0,
            "sigma": 0,
            "trend_ratio": 0,
            "spike_freq": 0,
            "market_type": "Not enough data"
        }

    mu = returns.mean()
    sigma = returns.std()

    trend_ratio = abs(mu) / sigma if sigma > 0 else 0

    if sigma > 0:
        z = (returns - mu) / sigma
        spike_freq = np.mean(np.abs(z) > 3)
    else:
        spike_freq = 0

    # classificazione
    if trend_ratio > 0.25: # mercato fortemente direzionale
        market_type = "Trend Market"
    elif trend_ratio < 0.10 and abs(mu) < 0.0005:
        market_type = "Mean-Reversion Market" # mercati poco direzionali
    elif spike_freq > 0.10:
        market_type = "Behavioural / Meme Market"
    elif mu < 0:
        market_type = "Downtrend / Reversal Market"
    else:
        market_type = "Neutral / No clear regime"

    return {
        "mu": float(mu),
        "sigma": float(sigma),
        "trend_ratio": float(trend_ratio),
        "spike_freq": float(spike_freq),
        "market_type": market_type
    }

def plot_spike_comparison(prices_dict, lookback=30, k=3):
    """
    prices_dict = {"RIVN": prices_rivn, "PENN": prices_penn}
    Confronta il numero di spike (|z| > k) per ciascun titolo.
    """
    spike_counts = {}

    for ticker, prices in prices_dict.items():
        logret = np.log(prices / prices.shift(1)).dropna()

        mu = logret.rolling(lookback).mean()
        sigma = logret.rolling(lookback).std()

        z = (logret - mu) / sigma
        spikes = (np.abs(z) > k)

        spike_counts[ticker] = int(spikes.sum().iloc[0])

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(8,5))
    ax.bar(spike_counts.keys(), spike_counts.values(), color=["#1F77B4", "#E98F2A"])

    ax.set_ylabel("# Spikes (|z| > 3)", fontsize=12)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.show()

def ensure_price_series(prices):
    """
    Converte qualsiasi input della forma usata nel tuo codice
    in una Series 1D di float.
    """
    import pandas as pd
    import numpy as np

    # Caso 1: è già una Series
    if isinstance(prices, pd.Series):
        return pd.to_numeric(prices, errors='coerce').dropna()

    # Caso 2: è un DataFrame e contiene la colonna 'close' o 'Close'
    if isinstance(prices, pd.DataFrame):
        for col in ["close", "Close", "Price", "price"]:
            if col in prices.columns:
                return pd.to_numeric(prices[col], errors='coerce').dropna()
        # Se non troviamo la colonna giusta → prendi la prima colonna numerica
        for col in prices.columns:
            try:
                return pd.to_numeric(prices[col], errors='coerce').dropna()
            except:
                continue
        raise ValueError("Nessuna colonna numerica trovata nei prezzi.")

    # Caso 3: è lista/array
    if isinstance(prices, (list, tuple, np.ndarray)):
        return pd.Series(prices).astype(float)

    raise TypeError(f"Formato prezzi non riconosciuto: {type(prices)}")
       
def compute_drawdown(prices):
    """
    Calcola il drawdown percentuale:
    DD(t) = P(t)/max(P[0..t]) - 1
    """
    prices = ensure_price_series(prices)
    running_max = prices.cummax()
    dd = prices / running_max - 1.0
    return dd

def plot_drawdown_comparison(prices_dict):
    """
    Confronta il drawdown di più titoli (es. RIVN e PENN)
    """
    plt.figure(figsize=(12,5))

    for ticker, prices in prices_dict.items():
        dd = compute_drawdown(prices)
        plt.plot(dd.index, dd.values, linewidth=1.5, label=f"{ticker}")

    plt.ylabel("Drawdown (%)", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    
    ticker = 'GLD'
    interval = '1wk'
    n_points = 1000
    
    fee_perc=0.001
    end_date = dt.datetime(2025, 11, 14, 14, 0) 

    prices = download_last_n(ticker, end_date,interval, n_points) # estraggo dati da Yahoo Finance: coppie (data,prezzo)
    initial_cash =  prices.iloc[0].item() * 10

    color_map = {
    "BuyAndHoldAgent":            "#4E4E4E",
    #"RandomAgent":                "",
    "TrendAgent":                 "#E98F2A",   
    "DynamicFractionAgent":       "#1F77B4",   
    "MeanReversionAgent":         "#2CA02C",  
    "MomentumAgent":              "#D62728",   
    "VolAgent":                   "#05B8CC",  
    "VolTrendAgent":              "#9467BD",   
    #"LossAversionAgent":          "#FFD700", # giallo  
    #"BreakoutAgent":              "#8D6613", # marrone 
    #"DispositionEffectAgent":     "black"   
    }

    trend_agents = {'BuyAndHoldAgent': BuyAndHoldAgent(), 'TrendAgent':TrendAgent(), 'DynamicFractionAgent':DynamicFractionAgent(), 'MomentumAgent':MomentumAgent(), 'VolTrendAgent':VolTrendAgent()}
    #vol_agents={ 'RandomAgent': RandomAgent(), 'VolTrendAgent': VolTrendAgent(), 'VolAgent': VolAgent()}
    #behav_agents={'BuyAndHoldAgent': BuyAndHoldAgent(), 'RandomAgent': RandomAgent(), 'LossAversionAgent': LossAversionAgent(), 'DispositionEffectAgent': DispositionEffectAgent()}
    bt_trend = backtest(prices, trend_agents, initial_cash, fee_perc)
    #bt_vol = backtest(prices, vol_agents, initial_cash, fee_perc)
    
    #plot_price(color_map, ticker, prices, interval,save_mode="show")
    #plot_volatility(color_map, prices, window=20, save_mode="show")
    #plot_portfolios(color_map, bt_trend, ticker, interval, fee_perc)
    #plot_portfolios(color_map, bt_vol, ticker, interval, fee_perc)
    #plot_excess_returns(color_map, bt_trend, ticker, interval, fee_perc, reference="BuyAndHoldAgent") # confronto le (strategie - random) vs B&H
    #plot_excess_returns(color_map, bt, ticker, interval, fee_perc, reference="RandomAgent") # confronto le (strategie - B&H) vs random
    plot_trend_ratio_gld(end_date)

    prices_rivn = download_last_n("RIVN", end_date, "1d", 1000)
    prices_penn = download_last_n("PENN", end_date, "1d", 1000)
    prices_dict = {"RIVN": prices_rivn, "PENN": prices_penn}

    #plot_spike_comparison(prices_dict, lookback=30, k=3)
    #plot_drawdown_comparison(prices_dict)

   
   


    









