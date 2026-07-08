

import numpy as np
from pypfopt.efficient_frontier import EfficientFrontier

def optimize_portfolio(mu, S):
    """Maximize Sharpe Ratio. Returns (weights, performance_tuple)."""
    ef = EfficientFrontier(mu, S, weight_bounds=(0, 1))
    ef.max_sharpe()
    weights = ef.clean_weights()
    perf = ef.portfolio_performance(verbose=False)
    return weights, perf

def backtest(returns, weights, benchmark_weights):
    """
    Compute cumulative returns for strategy and benchmark.
    Returns: (strategy_cum, benchmark_cum, strategy_returns, benchmark_returns)
    """
    strat_ret = (returns * weights).sum(axis=1)
    bench_ret = (returns * benchmark_weights).sum(axis=1)
    strat_cum = (1 + strat_ret).cumprod()
    bench_cum = (1 + bench_ret).cumprod()
    return strat_cum, bench_cum, strat_ret, bench_ret

def calc_performance_metrics(cum_ret, ret_series):
    """Calculate total return, annualized, Sharpe, max drawdown."""
    total = cum_ret.iloc[-1] - 1
    annual = (1 + total) ** (252 / len(ret_series)) - 1
    sharpe = (ret_series.mean() * 252) / (ret_series.std() * np.sqrt(252))
    drawdown = (cum_ret / cum_ret.cummax() - 1).min()
    return total, annual, sharpe, drawdown