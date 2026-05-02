# analyze_market_info.py

import os
import json
import pandas as pd

BASE_DIR = r"C:\Users\mmont\Desktop\ProblemSolving\progetto\Data"

def load_info_for_interval(interval, sort_by="sigma", ascending=False):
    """
    Legge in automatico tutti i file:
        Data/<TICKER>/Info_<interval>.txt

    Restituisce un DataFrame con:
        ticker, mu, sigma, trend_ratio, spike_freq, market_type
    ordinato in base al parametro richiesto.
    """

    rows = []

    # scorro tutte le sottocartelle (tickers)
    for ticker in os.listdir(BASE_DIR):

        ticker_dir = os.path.join(BASE_DIR, ticker)
        if not os.path.isdir(ticker_dir):
            continue

        fname = os.path.join(ticker_dir, f"Info_{interval}.txt")
        if not os.path.exists(fname):
            continue

        try:
            with open(fname, "r", encoding="utf-8") as f:
                lines = f.readlines()

            # ultima parte JSON
            data_json = json.loads("".join(lines[2:]))

            rows.append({
                "ticker": ticker,
                "mu": data_json.get("mu", None),
                "sigma": data_json.get("sigma", None),
                "trend_ratio": data_json.get("trend_ratio", None),
                "spike_freq": data_json.get("spike_freq", None),
                "market_type": data_json.get("market_type", None)
            })

        except Exception as e:
            print(f"[ERRORE] Problema leggendo {fname}: {e}")

    # costruisco tabella
    df = pd.DataFrame(rows)

    if df.empty:
        print(f"Nessun file Info_{interval}.txt trovato.")
        return df

    # ordino
    df = df.sort_values(by=sort_by, ascending=ascending)

    return df


def print_interval_info(interval, sort_by="sigma", ascending=False):
    """
    Stampa tabella ordinata per la granularità scelta.
    """

    df = load_info_for_interval(interval, sort_by, ascending)

    if df.empty:
        return

    print("\n" + "="*50)
    print(f"DATI PER INTERVALLO = {interval}")
    print("="*50)
    print(df.to_string(index=False))


if __name__ == "__main__":

    # esempio: tutte le info per la granularità 1d ordinate per sigma decrescente
    print_interval_info("1d", sort_by="trend_ratio", ascending=False)

    # puoi fare anche:
    # print_interval_info("1h", sort_by="mu")
    # print_interval_info("1wk", sort_by="trend_ratio")
    # print_interval_info("1m", sort_by="spike_freq")





    
