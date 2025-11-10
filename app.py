import os
import json
from flask import Flask, request, jsonify, render_template, url_for
from demo import main, STOCK_NAME, W1, W2, BUY_TH, SELL_TH, load_close_series, START_DATE_STR, END_DATE_STR
from backtest import backtest_weekly
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

app = Flask(__name__)

# 確保圖片儲存的資料夾存在
PLOTS_DIR = 'static/plots'
if not os.path.exists(PLOTS_DIR):
    os.makedirs(PLOTS_DIR)

# 設定基本參數路由，讓前端能取得 W1, W2 等資訊
@app.route("/api/config", methods=["GET"])
def get_config():
    return jsonify({
        "stock_name": STOCK_NAME,
        "w1": W1,
        "w2": W2,
        "buy_th": BUY_TH,
        "sell_th": SELL_TH,
        "start_date": START_DATE_STR,
        "end_date": END_DATE_STR
    })

# 即時分析 API
@app.route("/api/analyze", methods=["POST"])
def analyze():
    data = request.json
    query = data.get("query", "").strip()
    
    if not query:
        return jsonify({"error": "請提供有效的問題 (Query)！"}), 400
    
    try:
        # 呼叫 demo.py 中的核心分析邏輯
        result = main(query)
        
        # 為了保持 API 簡潔，我們只回傳關鍵結果
        response = {
            "stock_name": STOCK_NAME,
            "tech_score": result["tech_detail"]["TechScore"],
            "sentiment_index": result["sentiment_index"],
            "buy_score": round(result["buy_score"], 2),
            "action": result["action"],
            "explanation": result["explanation"],
            "counts": result["counts"],
            "tech_detail": result["tech_detail"] # 包含詳細指標
        }
        return jsonify(response)
    
    except Exception as e:
        print(f"分析失敗: {e}")
        return jsonify({"error": f"後端分析失敗，請檢查日誌: {e}"}), 500

# 回測圖表生成 API
@app.route("/api/backtest_plots", methods=["GET"])
def backtest_plots():
    """運行回測並將結果圖表存為靜態檔案，回傳圖片 URL。"""
    
    equity_filename = f'strategy_equity_{W1}_{W2}.png'
    trades_filename = f'trade_signals_{W1}_{W2}.png'
    equity_path = os.path.join(PLOTS_DIR, equity_filename)
    trades_path = os.path.join(PLOTS_DIR, trades_filename)

    # 檢查快取：如果圖表已存在，直接回傳 URL
    if os.path.exists(equity_path) and os.path.exists(trades_path):
         return jsonify({
             "equity_url": url_for('static', filename=f'plots/{equity_filename}'),
             "trades_url": url_for('static', filename=f'plots/{trades_filename}')
         })

    try:
        # 執行回測，使用 demo.py 中定義的參數
        summary, equity, trades = backtest_weekly(
            w1=W1, w2=W2, buy_th=BUY_TH, sell_th=SELL_TH
        )
    except Exception as e:
        print(f"回測失敗: {e}")
        return jsonify({"error": f"回測引擎失敗: {e}"}), 500
    
    # ----------------------------------------------------
    # 1. 策略淨值圖 (Strategy Equity)
    # ----------------------------------------------------
    if not equity.empty:
        # 計算 Buy & Hold 基準 (需重新實現，不能依賴 backtest.py 的主執行區塊)
        bnh_close = load_close_series()
        start_eval = pd.to_datetime(START_DATE_STR)
        end_eval = pd.to_datetime(END_DATE_STR)
        
        bnh_start_price = float(bnh_close.loc[bnh_close.index >= start_eval].iloc[0])
        bnh_shares = equity['equity'].iloc[0] / bnh_start_price # 初始資金計算股數
        
        bnh_curve = []
        for d in equity.index:
            try:
                p = float(bnh_close.loc[d])
                bnh_curve.append(bnh_shares * p)
            except:
                bnh_curve.append(np.nan) 
        
        bnh_end_price = float(bnh_close.iloc[-1])
        bnh_roi = ((bnh_shares * bnh_end_price) / (bnh_shares * bnh_start_price) - 1) * 100
        strategy_roi = summary['total_return_pct']
        
        plt.figure(figsize=(10, 5))
        plt.plot(equity.index, equity["equity"], 
                 label=f"Strategy Equity (ROI: {strategy_roi:.2f}%)")
        plt.plot(equity.index, bnh_curve, 
                 label=f"Buy & Hold (ROI: {bnh_roi:.2f}%)", linestyle="--", color="orange")
        
        plt.xlabel("Date")
        plt.ylabel("Equity Value")
        plt.title(f"{STOCK_NAME} Strategy vs. Benchmark ({start_eval.strftime('%Y-%m-%d')} - {end_eval.strftime('%Y-%m-%d')})")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(equity_path)
        plt.close()

    # ----------------------------------------------------
    # 2. 買賣點圖 (Trade Signals)
    # ----------------------------------------------------
    if not trades.empty:
        price_series = load_close_series().loc[start_eval:end_eval]

        plt.figure(figsize=(12, 5))
        plt.plot(price_series.index, price_series.values,
                 label=f"{STOCK_NAME} Close Price", color="gray")

        buys = trades[trades['action'] == 'BUY']
        sells = trades[trades['action'] == 'SELL']

        plt.scatter(buys['date'], buys['price'], marker="^", color="green", s=60, label="BUY")
        plt.scatter(sells['date'], sells['price'], marker="v", color="red", s=60, label="SELL")

        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.title(f"{STOCK_NAME} Price with Buy/Sell Signals (W1={W1}, W2={W2})")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(trades_path)
        plt.close()

    return jsonify({
        "equity_url": url_for('static', filename=f'plots/{equity_filename}'),
        "trades_url": url_for('static', filename=f'plots/{trades_filename}')
    })


# 網站主頁
@app.route("/", methods=["GET"])
def index():
    return render_template('index.html')

if __name__ == "__main__":
    if 'GEMINI_API_KEY' not in os.environ:
         print("警告: 未設定 GEMINI_API_KEY 環境變數，LLM 分析功能將無法使用。")
    
    app.run(host="0.0.0.0", port=5000, debug=True)