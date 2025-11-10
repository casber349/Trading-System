document.addEventListener('DOMContentLoaded', () => {
    const analyzeButton = document.getElementById('analyze-button');
    const queryInput = document.getElementById('query-input');
    const loadingCard = document.getElementById('loading');
    const resultCard = document.getElementById('analysis-result');
    const actionTextSpan = document.getElementById('action-text');

    // 初始化：載入配置參數和回測圖
    loadConfigAndPlots();

    analyzeButton.addEventListener('click', () => {
        const query = queryInput.value.trim();
        if (query) {
            runAnalysis(query);
        } else {
            alert('請輸入你對股票的操作問題！');
        }
    });

    /**
     * 從後端 API 取得 W1, W2 等配置參數並更新 UI
     */
    async function loadConfigAndPlots() {
        try {
            // 1. 載入配置
            const configResponse = await fetch('/api/config');
            const config = await configResponse.json();
            
            // 更新 UI 標題與描述
            document.getElementById('page-title').textContent = `${config.stock_name} Quant Analysis`;
            document.getElementById('main-title').textContent = `${config.stock_name} 量化分析儀 (W1=${config.w1}, W2=${config.w2})`;
            document.getElementById('config-desc').innerHTML = `
                使用 <strong>技術分數 (W1)</strong> 和 <strong>新聞情緒分數 (W2)</strong> 綜合評估 ${config.stock_name} 的投資建議。<br>
                買入門檻: ≥ ${config.buy_th}, 賣出/清倉門檻: ≤ ${config.sell_th}。
            `;
            queryInput.placeholder = `在此輸入問題，例如：我該如何操作 ${config.stock_name} 的部位?`;
            
            // 2. 載入回測圖
            const plotResponse = await fetch('/api/backtest_plots');
            const plots = await plotResponse.json();
            
            if (plots.error) {
                document.getElementById('backtest-period').textContent = `錯誤: ${plots.error}`;
                return;
            }
            
            const equityImg = document.getElementById('equity-plot');
            const tradesImg = document.getElementById('trades-plot');
            
            equityImg.src = plots.equity_url;
            tradesImg.src = plots.trades_url;
            
            // 圖片載入完成後顯示
            equityImg.onload = () => equityImg.style.display = 'block';
            tradesImg.onload = () => tradesImg.style.display = 'block';

            document.getElementById('backtest-period').textContent = `回測區間: ${config.start_date} - ${config.end_date}`;
            
        } catch (error) {
            console.error('配置或回測圖載入失敗:', error);
            document.getElementById('config-desc').textContent = '初始化失敗，請檢查後端服務是否運行。';
        }
    }

    /**
     * 執行分析 API 呼叫
     * @param {string} query - 使用者輸入的問題
     */
    async function runAnalysis(query) {
        // 隱藏舊結果，顯示載入中
        resultCard.style.display = 'none';
        loadingCard.style.display = 'block';
        
        try {
            const response = await fetch('/api/analyze', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ query: query })
            });

            const result = await response.json();

            if (result.error) {
                alert(`分析錯誤: ${result.error}`);
                console.error(result.error);
                return;
            }

            // 3. 渲染結果到 DOM
            renderResult(result);

        } catch (error) {
            alert('無法連線到後端 API。');
            console.error('API 連線錯誤:', error);
        } finally {
            // 無論成功或失敗，都隱藏載入中
            loadingCard.style.display = 'none';
        }
    }

    /**
     * 渲染分析結果
     * @param {object} result - 分析結果數據
     */
    function renderResult(result) {
        // 分數
        document.getElementById('tech-score').textContent = result.tech_score;
        document.getElementById('sentiment-score').textContent = result.sentiment_index;
        document.getElementById('buy-score').textContent = result.buy_score;

        // 決策
        actionTextSpan.textContent = result.action;
        actionTextSpan.className = ''; // 重置 class
        actionTextSpan.classList.add(`action-${result.action.toLowerCase()}`);
        
        // LLM 解釋
        document.getElementById('explanation-text').textContent = result.explanation;

        // 情緒統計
        document.getElementById('pos-count').textContent = result.counts.Positive;
        document.getElementById('neu-count').textContent = result.counts.Neutral;
        document.getElementById('neg-count').textContent = result.counts.Negative;

        // 詳細指標
        const td = result.tech_detail;
        document.getElementById('tech-details-text').textContent = 
            `MA_signal: ${td.MA_signal}\n` +
            `RSI_value: ${td.RSI_value}\n` +
            `RSI_signal: ${td.RSI_signal}\n` +
            `MACD_signal: ${td.MACD_signal}\n` +
            `TechScore: ${td.TechScore}`;


        resultCard.style.display = 'block';
    }
});