from datetime import datetime
import yfinance as yf
import pandas as pd
import numpy as np
import os
import backtrader as bt
import matplotlib.pyplot as plt
from pypfopt import risk_models, black_litterman, BlackLittermanModel, EfficientFrontier, objective_functions

def rebalance_portfolio(target_weights, prices, current_positions, cash=0.0):
    """
    Rebalance entire portfolio to `target_weights` at given `prices`.
    Returns trades DataFrame, new_positions dict, new_weights Series and summary dict.
    """
    target = pd.Series(target_weights).astype(float)
    price_s = pd.Series(prices).astype(float).reindex(target.index)
    curr_shares = pd.Series(current_positions).reindex(target.index).fillna(0).astype(int)

    curr_values = curr_shares * price_s
    total_value = curr_values.sum() + float(cash)
    if total_value <= 0:
        raise ValueError('Total portfolio value <= 0; cannot rebalance')

    desired_values = (target / target.sum()) * total_value
    trade_values = desired_values - curr_values
    trade_shares = (trade_values / price_s).fillna(0).round().astype(int)

    buy_cost = (trade_shares.clip(lower=0) * price_s).sum()
    sell_proceeds = (-(trade_shares.clip(upper=0)) * price_s).sum()
    net_cash_needed = buy_cost - sell_proceeds

    # Use cash and proceeds to fund buys; if insufficient, scale down buys proportionally
    if net_cash_needed > cash and buy_cost > 0:
        available_for_buys = float(cash) + float(sell_proceeds)
        if available_for_buys <= 0:
            # cannot buy; only allow sells
            trade_shares = trade_shares.clip(upper=0)
        else:
            scale = available_for_buys / float(buy_cost)
            scaled_buys = (trade_shares.clip(lower=0) * scale).round().astype(int)
            trade_shares = trade_shares.clip(upper=0) + scaled_buys
        buy_cost = (trade_shares.clip(lower=0) * price_s).sum()
        sell_proceeds = (-(trade_shares.clip(upper=0)) * price_s).sum()
        net_cash_needed = buy_cost - sell_proceeds

    new_cash = float(cash) - float(net_cash_needed)
    new_positions = (curr_shares + trade_shares).astype(int)
    new_values = new_positions * price_s
    new_total = new_values.sum() + new_cash
    new_weights = new_values / new_total

    trades_df = pd.DataFrame({
        'price': price_s,
        'current_shares': curr_shares,
        'current_value': curr_shares * price_s,
        'target_weight': target,
        'trade_shares': trade_shares,
        'trade_value': trade_shares * price_s,
        'new_shares': new_positions,
        'new_value': new_positions * price_s
    }).fillna(0)
    trades_df['current_weight'] = trades_df['current_value'] / float(total_value)
    trades_df['new_weight'] = trades_df['new_value'] / float(new_total) if new_total>0 else 0
    trades_df['trade_type'] = trades_df['trade_shares'].apply(lambda x: 'buy' if x>0 else ('sell' if x<0 else 'hold'))

    summary = {
        'total_before': float(total_value),
        'total_after': float(new_total),
        'cash_before': float(cash),
        'cash_after': float(new_cash),
        'buy_cost': float((trade_shares.clip(lower=0) * price_s).sum()),
        'sell_proceeds': float((-(trade_shares.clip(upper=0)) * price_s).sum())
    }

    return trades_df, new_positions.to_dict(), new_weights, summary

def simulate_rebalancing(
    price_history,
    target_weights,
    start_date,
    end_date,
    init_positions,     
    init_cash,          
    trigger_threshold=0.05
):
# Validate input
    tw = pd.Series(target_weights, dtype=float)
    tickers = list(tw.index)

    if init_positions is None:
        raise ValueError("init_positions must be provided (cannot be None).")

    if init_cash is None:
        raise ValueError("init_cash must be provided (cannot be None).")

    # Clean init_positions to ensure consistent structure
    positions = (
        pd.Series(init_positions)
        .reindex(tickers)
        .fillna(0)
        .astype(int)
        .to_dict()
    )
    cash = float(init_cash)

# Prepare price history
    ph = price_history.copy()
    if not isinstance(ph.index, pd.DatetimeIndex):
        ph.index = pd.to_datetime(ph.index)
    ph = ph.sort_index()
    ph = ph.reindex(columns=tickers)

    trading_dates = ph.loc[start_date:end_date].index
    if len(trading_dates) == 0:
        raise ValueError("No trading dates available for given period.")

# Simulation loop
    events = []

    for dt in trading_dates:
        prices_dt = ph.loc[dt]

        # Skip days where any price is missing
        if prices_dt.isna().any():
            continue

        curr_shares = pd.Series(positions).reindex(tickers).fillna(0)
        curr_values = curr_shares * prices_dt
        total_val = curr_values.sum() + cash

        # Skip if portfolio is empty/broken
        if total_val <= 0:
            continue

        curr_weights = curr_values / total_val
        deviations = (curr_weights - tw).abs()

        triggered = (deviations > trigger_threshold).any()

        # Fallback trigger: rebalance at end of Q1 2025
        time_triggered = (dt == pd.Timestamp("2025-03-31"))
        
        if dt == pd.Timestamp("2025-03-31"):
           print("DEBUG: Checking Q1-end date →", dt)
           print("triggered deviation:", triggered)
           print("time-triggered:", time_triggered)
           print("max deviation:", deviations.max())


        if triggered or time_triggered:
            exceed = deviations[deviations > trigger_threshold]

            # Perform full rebalance
            trades_df, new_positions, new_weights, summary = rebalance_portfolio(
                tw,
                prices_dt,
                positions,
                cash=cash
            )

            trades_nonhold = trades_df[trades_df["trade_type"] != "hold"]

            event = {
                "date": dt,
                "tickers_exceeding": exceed.to_dict(),
                "max_deviation": float(exceed.max()),
                "n_exceeding": int(len(exceed)),
                "buy_cost": summary["buy_cost"],
                "sell_proceeds": summary["sell_proceeds"],
                "cash_before": summary["cash_before"],
                "cash_after": summary["cash_after"],
                "total_before": summary["total_before"],
                "total_after": summary["total_after"],
                "trades": trades_nonhold.reset_index().to_dict("records"),
                "new_weights": new_weights.to_dict(),
                "new_positions": new_positions
            }

            events.append(event)
            last_rebalance_date = dt

            # Update state for next day
            positions = {k: int(v) for k, v in new_positions.items()}
            cash = float(summary["cash_after"])

# Summary
    if len(events) == 0:
        events_df = pd.DataFrame()
    else:
        events_df = pd.DataFrame([
            {
                "date": e["date"],
                "n_exceeding": e["n_exceeding"],
                "max_deviation": e["max_deviation"],
                "tickers_exceeding": e["tickers_exceeding"],
                "buy_cost": e["buy_cost"],
                "sell_proceeds": e["sell_proceeds"],
                "cash_after": e["cash_after"],
            }
            for e in events
        ])

    return events_df, positions, cash, events
