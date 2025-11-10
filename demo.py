import os
from gnews import GNews
from transformers import pipeline
import pandas as pd
from google import genai  # <-- 已替換為 Gemini API

# ================== 參數設定 (集中管理) ==================
CSV_PATH   = r"NVDA.csv"   # 股票資料 CSV 路徑
STOCK_NAME = "NVDA"        # 股票代號
QUERY      = "NVDA"        # 新聞查詢字串
N_NEWS     = 30            # 想抓的新聞篇數
W1, W2     = 0.6, 0.4      # **核心權重**
BUY_TH     = 50            # 買入門檻
SELL_TH    = 30            # 賣出門檻
# 回測參數 (用於 backtest.py)
INITIAL_CAPITAL = 10000.0  # 初始資金
START_DATE_STR = "2025-01-01" # 回測起始日
END_DATE_STR = "2025-11-01"   # 回測結束日

# 初始化 Gemini Client
# 請確保你的 GEMINI_API_KEY 環境變數已設定

print(f"DEBUG: GEMINI_API_KEY is set: {bool(os.environ.get('GEMINI_API_KEY'))}")
client = genai.Client()


# ================== 原本的技術與情緒函式 ==================
def load_close_series(csv_path=CSV_PATH, lookback_days=1500):
    df = pd.read_csv(csv_path)
    date_col = None
    for c in df.columns:
        if str(c).lower() in {"date", "time", "交易日期"}:
            date_col = c
            break
    if date_col is None:
        raise ValueError("CSV 檔找不到日期欄")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).set_index(date_col).sort_index()

    close_col = None
    for c in ["Close", "Adj Close", "Price", "收盤", "收盤價"]:
        if c in df.columns:
            close_col = c
            break
    if close_col is None:
        raise ValueError("CSV 檔找不到收盤價欄")

    close = pd.to_numeric(df[close_col], errors="coerce").dropna()
    close = close.asfreq("B", method="pad")
    close = close.tail(lookback_days)
    return close.rename("Close")


def compute_technical_score(csv_path=CSV_PATH, lookback_days=1500):
    close = load_close_series(csv_path, lookback_days)

    ma_signal = 0
    if len(close) >= 60:
        ma20 = close.rolling(20).mean()
        ma60 = close.rolling(60).mean()
        ma_signal = 1 if ma20.iloc[-1] > ma60.iloc[-1] else -1

    rsi_signal, rsi = 0, None
    if len(close) >= 15:
        chg = close.diff()
        avg_gain = chg.clip(lower=0).tail(14).mean()
        avg_loss = (-chg.clip(upper=0)).tail(14).mean()
        rsi = 100.0 if avg_loss == 0 else 100 - (100 / (1 + avg_gain / avg_loss))
        if rsi < 30:
            rsi_signal = 2
        elif rsi < 50:
            rsi_signal = 1
        elif rsi < 60:
            rsi_signal = 0
        elif rsi < 70:
            rsi_signal = -1
        else:
            rsi_signal = -2

    macd_signal = 0
    if len(close) >= 26:
        ema12  = close.ewm(span=12, adjust=False).mean()
        ema26  = close.ewm(span=26, adjust=False).mean()
        macd   = ema12 - ema26
        signal = macd.ewm(span=9, adjust=False).mean()
        macd_signal = 1 if macd.iloc[-1] > signal.iloc[-1] else -1

    sum_signal = ma_signal + rsi_signal + macd_signal
    tech_score = (((sum_signal + 4) / 8) * 100) if (ma_signal or rsi_signal or macd_signal) else 50.0

    detail = {
        "MA_signal": ma_signal,
        "RSI_value": None if rsi is None else round(float(rsi), 2),
        "RSI_signal": rsi_signal,
        "MACD_signal": macd_signal,
        "TechScore": round(float(tech_score), 2),
    }
    return tech_score, detail


def fetch_titles(query=QUERY, n=N_NEWS, language="en", country="US", period="30d"):
    googlenews = GNews(language=language, country=country, period=period, max_results=n)
    items = googlenews.get_news(query) or []
    seen, titles = set(), []
    for it in items:
        t = (it.get("title") or "").strip()
        if t and t.lower() not in seen:
            seen.add(t.lower())
            titles.append(t)
        if len(titles) >= n:
            break
    return titles


def finbert_sentiment_index(titles):
    if not titles:
        # 如果沒有新聞，仍回傳中立分數 50.0
        return 50.0, {"Positive": 0, "Neutral": 0, "Negative": 0}, []

    nlp = pipeline("sentiment-analysis", model="yiyanghkust/finbert-tone")
    results = nlp(titles, truncation=True)

    counts = {"Positive": 0, "Neutral": 0, "Negative": 0}
    scores = []
    samples = []
    
    for t, r in zip(titles, results):
        label, score = r["label"], float(r["score"])
        counts[label] = counts.get(label, 0) + 1
        
        # *** 核心修正邏輯：應用你的新公式 ***
        if label == "Positive":
            # 50 + (score * 50) -> 範圍 (50 ~ 100)
            s = 50.0 + (score * 50.0)
        elif label == "Negative":
            # 50 - (score * 50) -> 範圍 (0 ~ 50)
            s = 50.0 - (score * 50.0)
        else: # Neutral
            # 中立固定為 50 分
            s = 50.0
        # *********************************
            
        scores.append(s)
        if len(samples) < 5:
            samples.append((t, label, round(score, 3)))

    # 最後再除以標籤總數（即 scores 總數）
    # 因為單篇分數已經在 0~100 之間，所以平均後就是最終指數
    sentiment_index = sum(scores) / len(scores) 
    return round(sentiment_index, 2), counts, samples


def explain_with_llm(user_query, stock_name, tech_detail,
                     sentiment_index, counts, samples,
                     buy_score, action, w1, w2):
    """
    把指標與最終決策丟給 LLM (Gemini)，請它用中文整理成解釋與建議。
    """
    # 整理成乾淨的文字 prompt
    tech_block = (
        f"MA_signal: {tech_detail['MA_signal']}\n"
        f"RSI_value: {tech_detail['RSI_value']}\n"
        f"RSI_signal: {tech_detail['RSI_signal']}\n"
        f"MACD_signal: {tech_detail['MACD_signal']}\n"
        f"TechScore: {tech_detail['TechScore']}\n"
    )

    news_block = f"SentimentIndex: {sentiment_index}\nCounts: {counts}\n"
    if samples:
        news_block += "Sample news (title, label, score):\n"
        for t, lab, sc in samples:
            news_block += f"- {t[:120]} → {lab} ({sc})\n"

    final_block = (
        f"加權公式: Score = {w1} * TechScore + {w2} * SentimentIndex\n"
        f"TechScore = {tech_detail['TechScore']}\n"
        f"SentimentIndex = {sentiment_index}\n"
        f"Score = {round(buy_score, 2)}\n"
        f"最終機器決策(不可更改): {action}\n"
        f"決策門檻: Buy >= {BUY_TH}, Sell <= {SELL_TH}, 其他為 Hold\n"
    )

    user_input = f"""
        使用者原始問題：
        {user_query}

        標的：{stock_name}

        [技術指標]
        {tech_block}

        [新聞/情緒分析]
        {news_block}

        [加權分數與決策]
        {final_block}

        請用繁體中文輸出，格式分成三個段落：
        1. 數據摘要（先講技術面，再講情緒面）
        2. 目前建議：直接用「{action}」這個決策，說明為何是這個結論，不要自己改成別的
        3. 結合使用者的問題下最後結論

        語氣偏向專業、冷靜，不要太誇張；不要做任何保證報酬。
    """

    # --- 替換為 GEMINI API 呼叫 ---
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=user_input,
        config=genai.types.GenerateContentConfig(
            system_instruction="你是一位專門分析美股與新聞情緒的投資顧問，回答一律使用繁體中文。",
        )
    )

    return response.text 

# ================== 主流程 ==================
def main(query):
    if(query == ""):
        query = input(f"請輸入你對 {STOCK_NAME} 的問題\n>> ")

    # 1. 技術分析
    tech_score, tech_detail = compute_technical_score()

    # 2. 新聞 + FinBERT 情緒
    titles = fetch_titles()
    sentiment_index, counts, samples = finbert_sentiment_index(titles)

    # 3. 加權分數 & 機器決策
    buy_score = W1 * tech_score + W2 * sentiment_index

    def decision(score):
        if score >= BUY_TH:
            return "BUY"
        if score <= SELL_TH:
            return "SELL"
        return "HOLD"

    action = decision(buy_score)

    # 4. 呼叫 LLM 產生說明
    explanation = explain_with_llm(
        user_query=query,
        stock_name=STOCK_NAME,
        tech_detail=tech_detail,
        sentiment_index=sentiment_index,
        counts=counts,
        samples=samples,
        buy_score=buy_score,
        action=action,
        w1=W1,
        w2=W2,
    )

    print("\n================= 原始數值 =================")
    print("Tech detail:", tech_detail)
    print("SentimentIndex:", sentiment_index)
    print("Counts:", counts)
    print(f"BuyScore = {W1:.1f}*Tech({tech_score:.2f}) + {W2:.1f}*Sent({sentiment_index:.2f}) = {buy_score:.2f}")
    print("Machine Decision:", action)

    print("\n================= LLM 說明 =================")
    print(explanation)

    # 修正點：必須回傳一個包含所有關鍵資訊的字典 (這是 app.py 所需的結構)
    return {
        "stock_name": STOCK_NAME,
        # 數值
        "tech_score": tech_score,
        "sentiment_index": sentiment_index,
        "buy_score": round(buy_score, 2), # 確保分數有格式化
        # 細節
        "tech_detail": tech_detail,
        "counts": counts,
        # 決策與說明
        "action": action,
        "explanation": explanation,
    }


if __name__ == "__main__":
    main("")