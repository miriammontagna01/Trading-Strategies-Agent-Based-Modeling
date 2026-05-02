from progettoPS import *
import os
import json
import datetime as dt

def save_market_info(tickers, intervals, n_points, end_date):
    """
    Per ogni ticker e per ogni granularità:
    - scarica i dati
    - calcola il regime di mercato
    - salva il risultato in: Data/<TICKER>/Info_<interval>.txt
    """

    base_dir = r"C:\Users\mmont\Desktop\ProblemSolving\progetto\Data"
    # cartella principale
    os.makedirs(base_dir, exist_ok=True)

    for ticker in tickers:

        print(f"\n=== Processing {ticker} ===")

        # cartella del ticker
        ticker_dir = os.path.join(base_dir, ticker)
        os.makedirs(ticker_dir, exist_ok=True)

        for interval in intervals:
            print(f"  - Interval {interval}")

            # SCARICO I DATI
            try:
                prices = download_last_n(ticker, end_date, interval, n_points)
            except Exception as e:
                print(f"[ERRORE] impossibile scaricare {ticker} {interval}: {e}")
                continue

            # CALCOLO REGIME
            regime = classify_market(prices)

            # SALVO SU FILE
            save_path = os.path.join(ticker_dir, f"Info_{interval}.txt")

            with open(save_path, "w", encoding="utf-8") as f:
                f.write(f"Ticker: {ticker}\n")
                f.write(f"Interval: {interval}\n")
                f.write(json.dumps(regime, indent=4))  # formato leggibile

            print(f"[OK] Salvato: {save_path}")


if __name__ == "__main__":
    
    tickers = [
        "SPY", "DIS", "TSLA", "KO", "AAPL", "MSFT", "GME", "SNAP",
        "PG", "PENN", "GLD", "USO", "BTC-USD", "NFLX", "NVDA", "T", "JPM",

        # Trend netto crescente negli ultimi ~4 anni
        "LLY",   # Eli Lilly
        "AVGO",  # Broadcom
        "SMCI",  # Super Micro Computer
        "META",  # Meta Platforms
        "XOM",   # Exxon Mobil

        # Trend netto decrescente negli ultimi ~4 anni
        "PYPL",  # PayPal
        "BABA",  # Alibaba
        "ZM",    # Zoom Video Communications
        "TLT",   # iShares 20+ Year Treasury Bond ETF
        "DOCU",  # DocuSign
    ]
    intervals = ["1d", "1h", "1m", "1wk"]
    n_points = 1000
    end_date = dt.datetime(2025, 11, 14, 14, 0)

    save_market_info(tickers, intervals, n_points, end_date)