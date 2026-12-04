# Tool-Using LLM Trading Agent with BM25 Memory and LoRA Fine-Tuning

An LLM stock-trading agent built on **Qwen2.5-1.5B-Instruct**. The model researches stocks by calling data tools in a multi-turn loop, learns from its past trades through a BM25 retrieval memory, is fine-tuned with LoRA on its own backtested decisions, and places orders on the **Alpaca** paper-trading API. Built as a course project at WPI (Fall 2026), starting from a course-provided starter notebook. Paper trading only.

## How it works

```mermaid
flowchart LR
    A[Alpaca account<br/>cash, positions] --> B[LLM agent<br/>Qwen2.5-1.5B + LoRA]
    T[Tools<br/>news, RSI, MACD,<br/>prices, quotes] <-->|tool calls| B
    M[BM25 memory<br/>past lessons] --> B
    B --> V[Parse + validate<br/>whitelist, qty 1-50]
    V --> O[Alpaca paper order<br/>sells capped at shares held]
    O --> R[Reflection<br/>after 30 loops]
    R --> M
```

1. **Research:** each loop researches up to 5 stocks: the 3 largest positions plus a rotating slice of the 100-stock universe. News and indicators are pre-fetched into the prompt, and the agent can call more tools for up to 6 turns per decision.
2. **Tools:** news from Alpaca; RSI and live quotes from Alpha Vantage; MACD and price history computed from yfinance. Results are cached on Google Drive.
3. **Robust parsing:** a 1.5B model often breaks the output format, so tool calls with a missing closing tag, arguments sent as strings, and decision JSON surrounded by reasoning text are all recovered. Orders are normalised (`"BUY"`, `"nvda"`, `"5"`) before validation.
4. **Execution rules:** market orders only, 1–50 shares per order, whitelisted symbols only, and sells capped at the shares held (no shorting).
5. **Memory:** 30 loops after an order, a reflection is written. Python computes the facts (stock, action, gain or loss on the trade itself); the LLM adds a one-sentence rule, which is kept only if it refers to signals that were actually observed and does not repeat a losing action. Lessons are retrieved by keyword overlap and ranked with BM25.

The loop counter and pending reflections are saved to Drive after every iteration, so a disconnected Colab session resumes where it stopped.

### No look-ahead in backtests

Every tool takes a `date` argument and returns only data available on that day: price history and MACD use bars up to that day, RSI uses the latest value on or before it, and the quote tool returns that day's close. The dispatcher drops any date the model invents.

### Training

- **Data:** the base model traded 60 historical days (Aug 14 – Nov 6, 2026). Each day with a valid trade was labelled *good* if the portfolio was not lower at the next close: 53 days logged, 32 good, 20 bad, 1 unlabelled.
- **LoRA SFT:** r = 8, alpha = 16, dropout 0.05 on `q_proj`/`v_proj` (1.09 M trainable parameters, 0.07%); 3 epochs, lr 2e-4; loss on the final decision JSON only.
- **Loss per epoch:** 0.329 → 0.160 → 0.104 on 32 examples (19 prompts left-truncated to 2,048 tokens, none dropped).

## Results

### Backtests (20 trading days, Oct 12 – Nov 6, 2026)

| Agent | Return | Filled trades | Orders rejected | Fallback days | Tool calls |
|---|---|---|---|---|---|
| Base model | −0.67% | 14 | 4 | 0 / 20 | 26 |
| **Fine-tuned (LoRA)** | **+0.25%** | **13** | **6** | **0 / 20** | **16** |
| Buy-and-hold SPY | −5.50% | – | – | – | – |

![Base vs fine-tuned backtest](figures/backtest_base_vs_finetuned.png)

The fine-tuned model finished 0.92 points ahead and made fewer tool calls, which fits the idea that it learned to reach a decision sooner. Neither model ever fell back to the default decision. **This comparison is in-sample:** the 20 test days fall inside the 60-day training window, and training examples were chosen because they were followed by gains on those days. Both models beat SPY mainly because they stayed mostly in cash during a falling market. Full turn-by-turn logs are in [`logs/backtests/`](logs/backtests/).

### Live paper trading (Nov 9–13, 2026)

| Metric | Value |
|---|---|
| Trading days run | 4 (Nov 9 lost to a Google Colab outage) |
| Decision loops | 594 |
| Orders filled | 474 |
| Orders refused by Alpaca | 26 (23 insufficient buying power, 3 wash-trade) |
| Reflections written to memory | 454 (a past lesson was retrieved in 558 of 594 loops) |
| Starting → final balance | $100,000.00 → $92,708.25 |
| **Account return over the week** | **−7.29%** (S&P 500 about +2.5%) |

![Live week equity](figures/live_week_equity.png)

| Day | Runtime | Loops | Fills | End equity (day P&L) |
|---|---|---|---|---|
| Tue 11/10 | CPU | 12 | 8 | $100,090.00 (+$90.00) |
| Wed 11/11 | CPU | 18 | 16 | $100,125.42 (+$71.01) |
| Thu 11/12 | GPU | 320 | 252 | $99,469.61 (−$654.60) |
| Fri 11/13 | GPU | 244 | 198 | $92,708.25 (−$6,794.91) |

On the slow CPU days the agent behaved much as in the backtest and was slightly positive. Once a GPU raised the loop rate to about one decision per minute, it traded continuously, and most of the loss came on Friday. Daily logs and summaries are in [`logs/live_week/`](logs/live_week/).

### Limitations (honest assessment)

- **Over-trading:** the system prompt requires a buy or sell in every decision, so trade frequency was set by hardware speed. On Thursday and Friday the agent bought $2.26 M and sold $2.05 M of stock on a $100k account.
- **Margin:** a cash-only buy limit was written but never deployed, so Alpaca's margin let positions reach 3.2× equity (cash −$222k at the peak). This multiplied Friday's losses.
- **Concentration:** trading focused on a few large tech stocks (AAPL, NVDA, AMD) during a week when NVIDIA fell about 12%.
- **Small model, format drift:** live prompts were long, and the model often wrote tool calls without the required tags; in 228 of 672 decision steps the agent had not called a tool itself (pre-fetched data was still in the prompt).
- **Memory quality:** a regex bug recorded the RSI period (14) instead of the RSI value in 72% of reflections, which made those lessons less specific.
- **Evaluation:** a 32-example training set and an in-sample comparison cannot show that fine-tuning improves trading.

The pipeline itself was reliable: no fallback days in 100 simulated days, and 594 live loops with every step error-handled. The losses came from trading frequency and leverage, not crashes.

## Repository contents

| Path | Contents |
|---|---|
| `trading_agent.ipynb` | Full pipeline with saved outputs |
| `lora_adapter/` | Trained LoRA adapter for Qwen2.5-1.5B-Instruct |
| `logs/backtests/` | Turn-by-turn logs of the 60-day training backtest and the 20-day base vs fine-tuned comparison |
| `logs/live_week/` | Daily logs and summaries of the four live trading days |
| `figures/` | Architecture diagram, backtest comparison, live-week equity |
| `requirements.txt` | Python dependencies |

## Running it

The notebook is written for **Google Colab** with a T4 GPU and stores its caches on Google Drive.

1. Open `trading_agent.ipynb` in Colab and set **Runtime → Change runtime type → T4 GPU**.
2. Add three Colab Secrets (key icon in the sidebar): `ALPACA_API_KEY`, `ALPACA_SECRET_KEY` (paper account) and `ALPHA_VANTAGE_API_KEY`.
3. To skip retraining, copy `lora_adapter/` to `MyDrive/stock_agent_cache/lora_adapter/` on your Google Drive.
4. Run Sections 1–3, then the Section 5 cells to trade (the loop only trades while the market is open). Sections 4a–4c rerun the backtest and LoRA training, which takes a few hours.

## Tech stack

Python · PyTorch · Hugging Face Transformers · PEFT (LoRA) · rank-bm25 · Alpaca API · Alpha Vantage · yfinance · Google Colab

## Disclaimer

Educational project. Paper trading only. Not financial advice.
