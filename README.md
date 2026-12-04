# LLM Trading Agent with BM25 Memory and LoRA Fine-Tuning

An LLM-powered stock trading agent built on **Qwen2.5-1.5B-Instruct**. The agent researches stocks through a multi-turn interaction with data tools, learns from past trades using a BM25-based retrieval memory, and fine-tunes its decision-making through LoRA using its own backtested trading decisions. It executes trades through the **Alpaca** paper-trading API. Developed as an NLP course project at WPI (Fall 2026).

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
1. **Stock Research:** In each decision loop, the agent researches up to five stocks: its three largest holdings and a rotating selection from a 100-stock universe. News and technical indicators are pre-fetched and added to the prompt, while the agent can request additional data through tool calls for up to six turns per decision.
2. **Data Tools:** Retrieves market news from Alpaca, RSI and live quotes from Alpha Vantage, and MACD and historical price data computed using yfinance. Retrieved data is cached on Google Drive to reduce redundant API calls.
3. **Robust Output Parsing:** Since smaller language models can struggle with structured output, the agent includes recovery mechanisms for malformed tool calls, missing closing tags, string-formatted arguments, and decision JSON embedded within reasoning text. Orders are also normalized (e.g., `"BUY"`, `"nvda"`, `"5"`) before validation.
4. **Trade Execution & Risk Controls:** Supports market orders only, with position sizes limited to 1–50 shares and trading restricted to whitelisted symbols. Sell orders are capped at the number of shares currently held, preventing short selling.
5. **Trade Reflection & Memory:** Every 30 decision loops following a trade, the agent generates a reflection on its trading experience. Python calculates the underlying trade facts (stock, action, and realized gain or loss), while the LLM contributes a one-sentence trading lesson. Lessons are retained only when they reference observed signals and do not reinforce previously losing actions. Relevant lessons are retrieved through keyword matching and ranked using BM25.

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

The fine-tuned model outperformed the base model by 0.92 points while making fewer tool calls, suggesting it learned to reach trading decisions more efficiently. Neither model relied on the default decision fallback.
### Live paper trading (Nov 9–13, 2026)


![Live week equity](figures/live_week_equity.png)



### Limitations (honest assessment)

- **Over-trading:** The system prompt required the agent to execute a buy or sell decision in every loop, making trade frequency largely dependent on hardware speed.
- **Portfolio Concentration:** Trading activity was concentrated in a handful of large technology stocks, particularly AAPL, NVDA, and AMD, during a week when NVIDIA declined by approximately 12%.
- **Small Model and Format Drift:** Long live prompts frequently caused the 1.5B model to generate tool calls without the required formatting tags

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
