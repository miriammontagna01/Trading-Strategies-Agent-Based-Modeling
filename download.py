import numpy as np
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
        raise ValueError("Granularità non supportata.")

    # calcolo intervallo da cui scaricare
    start_date = end_date - base_delta

    # download dati completi
    data = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        interval=interval,
        auto_adjust=True,  # aggiusta Open/High/Low/Close e Volume
        progress=False
    )

    if data.empty:
        raise RuntimeError("Nessun dato trovato per il ticker richiesto.")

    # ritorna TUTTE le colonne, non solo Close
    return data.tail(n_points)

if __name__ == "__main__": 
    ticker = 'TSLA'
    interval = '1d'
    n_points = 5
        
    fee_perc=0.001
    end_date = dt.datetime(2025, 11, 14, 14, 0) 

    prices = download_last_n(ticker, end_date,interval, n_points) 
    print(prices)