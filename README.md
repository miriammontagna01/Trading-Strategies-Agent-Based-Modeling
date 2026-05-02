# Trading Strategies and Agent-Based Modeling

This project explores the implementation and comparison of trading strategies acting on real financial time series through an agent-based framework developed in Python.

The main goal of the project is to study how different classes of agents behave under different market regimes and volatility conditions, with particular attention to the comparison between:
- rule-based trading strategies,
- machine-learning-driven strategies based on neural networks.

The project was developed in the context of the *Problem Solving* course during my master's studies in theoretical physics.

---

# Main Features

## Financial Time Series Analysis

Historical financial data were downloaded from Yahoo Finance and analyzed through several market indicators, including:
- volatility,
- trend ratio,
- spike frequency,
- drawdown analysis.

The study considered multiple NASDAQ and NYSE assets under both daily and weekly time resolutions. 

---

# Agent-Based Framework

Trading strategies were implemented as autonomous agents interacting with real financial time series. Each agent dynamically updates its portfolio and performs trading decisions according to its internal strategy.

Implemented rule-based agents include:
- Trend Agent
- Dynamic Fraction Agent
- Momentum Agent
- Volatility Trend Agent
- Mean Reversion Agent
- Volatility Agent

Both trend-following and contrarian approaches were investigated in different market conditions. 

---

# Machine Learning Models

The project also includes ML-driven trading agents based on neural networks trained to predict future returns from historical financial data.

Implemented architectures include:
- Feed-Forward Neural Network (FF),
- Long Short-Term Memory network (LSTMv1),
- Enhanced LSTM architecture with engineered features (LSTMv2). 

The ML-driven agents use the predicted returns to dynamically determine trading positions and portfolio exposure.

---

# Results

The simulations show that:
- strategy performance strongly depends on market regimes,
- trend-following agents are more effective in positive-trend markets,
- contrarian agents perform better in persistent downtrend conditions,
- ML-driven agents provide flexible and adaptive trading behavior thanks to the predictive capability of neural networks. 
