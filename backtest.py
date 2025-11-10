# backtest.py (修正版 - 邏輯與 demo.py 一致)

import demo # 統一從 demo.py 匯入所有參數與函式
import pandas as pd
from dataclasses import dataclass
import matplotlib.pyplot as plt
import datetime
import numpy as np
from gnews import GNews # backtest 需要精確的時間切片來抓取歷史新聞

# ========= 交易紀錄資料結構 =========
@dataclass
class Trade:
    date: pd.Timestamp
    action: str     # "BUY" or "SELL"
    price: float
    shares: float


# ========= 技術指標（依指定日期切片） - 確保與 demo.py 邏輯同步 =========
def compute_technical_score_at_date(close: pd.Series, asof_date: pd.Timestamp):
    """
    用「asof_date 以前（含當天）」的資料計算 TechScore，避免前視。
    MA 天數、RSI 訊號和 TechScore 公式已同步為 demo.py 中的邏輯。
    """
    sub = close.loc[:asof_date].copy()
    
    if len(sub) < 60: 
        return 50.0, {"MA_signal": 0, "RSI_value": None, "RSI_signal": 0, "MACD_signal": 0, "TechScore": 50.0}

    # 1. MA 訊號
    ma_short = sub.iloc[-20:].mean() 
    ma_long = sub.iloc[-60:].mean()
    ma_signal = 1 if ma_short > ma_long else (-1 if ma_short < ma_long else 0)

    # 2. RSI 訊號 (RSI14)
    delta = sub.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs)).iloc[-1]
    rsi_value = round(rsi, 2)
    # 訊號邏輯：標準的 70/30
    rsi_signal = 1 if rsi > 70 else (-1 if rsi < 30 else 0) 

    # 3. MACD 訊號 (快線與慢線的交叉)
    exp1 = sub.ewm(span=12, adjust=False).mean()
    exp2 = sub.ewm(span=26, adjust=False).mean()
    macd = exp1 - exp2
    signal = macd.ewm(span=9, adjust=False).mean()
    histogram = macd - signal
    macd_signal = 1 if histogram.iloc[-1] > 0 else (-1 if histogram.iloc[-1] < 0 else 0)

    # 4. 綜合分數 (TechScore) - 同步 demo.py 邏輯 (0-3 正訊號/3 * 100)
    score_sum = (ma_signal > 0) + (rsi_signal > 0) + (macd_signal > 0)
    score_minus = (ma_signal < 0) + (rsi_signal < 0) + (macd_signal < 0)
    
    tech_score = round((score_sum / 3) * 100, 2)
    if score_sum == score_minus: # 中立情況
        tech_score = 50.0

    detail = {
        "MA_signal": ma_signal,
        "RSI_value": rsi_value,
        "RSI_signal": rsi_signal,
        "MACD_signal": macd_signal,
        "TechScore": tech_score,
    }
    return tech_score, detail


# ========= 產生每週一的評估日期 (保留您的邏輯) =========
def weekly_dates(close: pd.Series, years=5):
    """
    產生近 N 年的「週一」評估日期；若當日非交易日，滾到下一個交易日。
    """
    start = close.index.max() - pd.DateOffset(years=years)
    # 先建出每週一
    mondays = pd.date_range(start=start.normalize(), end=close.index.max(), freq="W-MON")
    bd = pd.tseries.offsets.BusinessDay()
    eval_days = []
    
    # 僅篩選有 Close 價格的交易日
    for d in mondays:
        if d in close.index:
            eval_days.append(d)
        else:
            # 往後找下一個交易日 (最多找 7 天)
            roll = d
            for _ in range(7):
                roll = roll + bd
                if roll in close.index:
                    eval_days.append(roll)
                    break

    # 去重且排序
    return sorted(list(set(eval_days)))


# ========= 情緒：依日期抓當週新聞 + FinBERT (使用您提供的 GNews 邏輯) =========

# 使用一個簡單的日期切片，避免重複呼叫 GNews
_sentiment_cache = {}
def sentiment_for_date(d: pd.Timestamp, query: str = demo.QUERY, window_days: int = 3) -> float:
    """
    給 backtest 用的情緒指標：
    - 以日期 d 為中心，抓 d ± window_days 天的新聞
    - 用 demo.finbert_sentiment_index 算成 0~100 指數
    """
    key = d.strftime("%Y-%m-%d")
    if key in _sentiment_cache:
        return _sentiment_cache[key]

    # 決定搜尋日期區間 (Google News 以 date 物件為主)
    start = (d - pd.Timedelta(days=window_days)).date()
    end   = (d + pd.Timedelta(days=window_days)).date()

    # 由於 GNews 歷史新聞抓取限制，這裡使用 GNews 提供的日期篩選
    googlenews = GNews(language="en", country="US", max_results=demo.N_NEWS)
    googlenews.start_date = start
    googlenews.end_date = end

    # 使用 query，避免使用 demo.QUERY 導致與 webapp 衝突
    items = googlenews.get_news(query) or []
    titles = []
    seen = set()
    for it in items:
        t = (it.get("title") or "").strip()
        if t and t.lower() not in seen:
            seen.add(t.lower())
            titles.append(t)

    # 沒新聞 → 中立
    if not titles:
        idx = 50.0
        _sentiment_cache[key] = idx
        return idx

    # 用 demo.py 裡的 FinBERT 函式
    sentiment_index, _, _ = demo.finbert_sentiment_index(titles)

    _sentiment_cache[key] = sentiment_index
    return sentiment_index


# ========= 每週回測主程式 (交易邏輯修正為買入所有現金/賣出所有持股) =========
def backtest_weekly(
    csv_path=demo.CSV_PATH,
    w1=demo.W1,
    w2=demo.W2,
    buy_th=demo.BUY_TH,
    sell_th=demo.SELL_TH,
    use_sentiment=True, # 預設開啟情緒
    sentiment_provider=sentiment_for_date,
    initial_capital=demo.INITIAL_CAPITAL,
):
    """
    每週一評估一次策略，修正為買入所有可用現金，賣出所有持股。
    """
    close = demo.load_close_series(csv_path, lookback_days=2000)

    # 只保留回測區間內的資料 (使用 demo.py 的參數)
    start_eval = pd.to_datetime(demo.START_DATE_STR)
    end_eval = pd.to_datetime(demo.END_DATE_STR)
    close = close.loc[:end_eval] # 確保收盤價不會超過 end_eval

    eval_days = weekly_dates(close, years=5) # 抓長一點確保資料夠
    eval_days = [d for d in eval_days if start_eval <= d <= end_eval]

    # 初始資金 & 部位
    cash = float(initial_capital)
    position = 0.0               # 持有股數
    trades = []
    equity_curve = []
    
    # --- 交易迴圈 ---
    for d in eval_days:
        price = float(close.loc[d])

        # 技術分數（當日以前資料）
        tech_score, _ = compute_technical_score_at_date(close, d)

        # 情緒分數
        if use_sentiment and callable(sentiment_provider):
            sent = float(sentiment_provider(d))
        else:
            sent = 50.0  # 中立

        buy_score = w1 * tech_score + w2 * sent
        
        # 記錄當期資產
        equity = cash + position * price
        equity_curve.append(
            {"date": d, "equity": equity, "price": price, "tech": tech_score, "sent": sent, "score": buy_score,}
        )

        # --- 執行交易 ---
        # ✅ 買進邏輯：只要有買入訊號，就再買 1 股（可以一直累積部位）
        if buy_score >= buy_th:
            position += 1.0
            cash -= price
            position += price
            trades.append(Trade(date=d, action="BUY", price=price, shares=1.0))

        # ✅ 賣出邏輯：有賣出訊號就全數賣出（如果有持股）
        elif buy_score <= sell_th and position > 0:
            sell_value = position * price
            cash += sell_value
            trades.append(Trade(date=d, action="SELL", price=price, shares=position))
            position = 0.0


    equity_df = pd.DataFrame(equity_curve).set_index("date")
    trades_df = (
        pd.DataFrame([t.__dict__ for t in trades])
        if trades
        else pd.DataFrame(columns=["date", "action", "price", "shares"])
    )

    # 最終資產 (使用最後一個評估點的價格)
    final_equity = equity_df["equity"].iloc[-1] if not equity_df.empty else initial_capital
    total_return = (final_equity - initial_capital) / initial_capital

    summary = {
        "n_weeks": len(eval_days),
        "n_trades": len(trades_df),
        "total_return_pct": round(total_return * 100, 2),
        "last_equity": round(float(final_equity), 2),
    }
    return summary, equity_df, trades_df


# ======= 範例執行 (也修正為使用 demo.py 的參數) =======
if __name__ == "__main__":
    
    # 使用 demo.py 集中設定的參數
    summary, equity, trades = backtest_weekly(
        csv_path=demo.CSV_PATH,
        w1=demo.W1,
        w2=demo.W2,
        buy_th=demo.BUY_TH,
        sell_th=demo.SELL_TH,
        use_sentiment=True,
        sentiment_provider=sentiment_for_date,
        initial_capital=demo.INITIAL_CAPITAL
    )

    print("=== 回測摘要 ===")
    for k, v in summary.items():
        print(f"{k}: {v}")

    roi = summary["total_return_pct"]
    print(f"\n策略總投資報酬率（ROI）: {roi:.2f}%")
    
    # ----------------------------------------------------
    # ===== 計算 買入持有 (Buy and Hold) 基準 =====
    # ----------------------------------------------------
    bnh_close = demo.load_close_series(demo.CSV_PATH, lookback_days=2000)
    start_eval = pd.to_datetime(demo.START_DATE_STR)
    end_eval = pd.to_datetime(demo.END_DATE_STR)
    
    bnh_start_price = float(bnh_close.loc[bnh_close.index >= start_eval].iloc[0])
    bnh_end_price = float(bnh_close.loc[bnh_close.index <= end_eval].iloc[-1])
    
    bnh_shares = demo.INITIAL_CAPITAL / bnh_start_price
    bnh_final_equity = bnh_shares * bnh_end_price
    bnh_roi = (bnh_final_equity - demo.INITIAL_CAPITAL) / demo.INITIAL_CAPITAL * 100
    
    print(f"\n=== Buy & Hold Benchmark ({demo.START_DATE_STR} to {demo.END_DATE_STR}) ===")
    print(f"Final Equity: {bnh_final_equity:.2f}")
    print(f"Return ROI: {bnh_roi:.2f}%")
    
    
    # ===== 圖1：策略資產曲線 + Buy & Hold 資產曲線 (已改為英文) =====
    if not equity.empty:
        plt.figure(figsize=(10, 5))
        # 策略淨值標籤
        plt.plot(equity.index, equity["equity"], label=f"Strategy Equity (ROI: {roi:.2f}%)")
        
        # 繪製 B&H 曲線
        bnh_curve = []
        for d in equity.index:
            p = float(bnh_close.loc[d])
            bnh_curve.append(bnh_shares * p)
        
        # B&H 標籤
        plt.plot(equity.index, bnh_curve, 
                 label=f"Buy & Hold (ROI: {bnh_roi:.2f}%)", linestyle="--", color="orange")
        
        plt.xlabel("Date")
        # Y 軸標籤
        plt.ylabel("Equity") 
        # 標題
        plt.title(f"{demo.STOCK_NAME} Strategy vs. Benchmark ({demo.START_DATE_STR} - {demo.END_DATE_STR})") 
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()

    # ===== 圖2：股價 + 買賣點標記 (已改為英文) =====
    if not trades.empty:
        price_series = bnh_close.loc[start_eval:end_eval]

        plt.figure(figsize=(12, 5))
        plt.plot(price_series.index, price_series.values,
                 label=f"{demo.STOCK_NAME} Close Price", color="gray")

        trades_sorted = trades.sort_values("date").reset_index(drop=True)

        # 標記買賣點
        buys = trades_sorted[trades_sorted['action'] == 'BUY']
        sells = trades_sorted[trades_sorted['action'] == 'SELL']

        plt.scatter(buys['date'], buys['price'], marker="^", color="green", s=60, label="BUY")
        plt.scatter(sells['date'], sells['price'], marker="v", color="red", s=60, label="SELL")

        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.title(f"{demo.STOCK_NAME} Price with Buy/Sell Signals (W1={demo.W1}, W2={demo.W2})")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()
    else:
        # 這裡也改成英文
        print("\n[INFO] No trade records, skipping trade plot.")