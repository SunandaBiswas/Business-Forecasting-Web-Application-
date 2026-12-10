# GDIPLC Business Forecast

Monthly premium-collection forecasting for Green Delta Insurance PLC, as a two-page Streamlit app:

1. **Forecast** (`app.py`): forecasts **Nov 2026 to Dec 2027** from the history since Jan 2021, with a short business-insight note under every chart.
2. **Ask the Forecast** (`pages/1_Ask_the_Forecast.py`): a chatbot (RAG + Groq LLM) that answers plain-English questions from the app's own data.

It is the machine-learning counterpart to the growth-rate method in the Business Forecast Report, in the spirit of the
open-source project *Predictive analysis on Future sales*.

## What it forecasts
Premium collected per month (BDT crore, by credit date) for All business, Marine, Fire, Misc, Motor, Engineering and Aviation.

## How it works
- Seven models are backtested: seasonal naive, report-style growth rate, Holt-Winters, SARIMA, Ridge, MLP, ensemble. Each forecasts up to 14 months ahead from every month since Dec 2023 and is compared with actuals.
- The most accurate model is used for each business line. The report-style growth method is a benchmark only: it repeats last year's growth rate, which is not credible beyond 12 months.
- The 80% range comes from the model's own past misses at each distance ahead.
- The chatbot splits the data, forecasts, backtest results and aggregated report figures into 27 short passages, finds the ones closest to the question (TF-IDF search), and gives them to a Groq LLM that must answer only from them and cite them. With no key or no connection it shows the matching passages instead.

## Backtest results (data to Oct 2026, forecasts up to 14 months ahead)
| Series | Model used | Monthly error (WAPE) | 2-month total error | Repeat-last-year |
|---|---|---|---|---|
| All business | Holt-Winters (ETS) | 27.0% | 20.8% | 33.3% |
| Marine | SARIMA | 32.0% | 18.3% | 32.2% |
| Fire | Holt-Winters (ETS) | 41.8% | 31.6% | 54.5% |
| Misc | Ensemble | 34.0% | 24.5% | 41.5% |
| Motor | SARIMA | 15.6% | 8.8% | 16.2% |
| Engineering, Aviation | | 72-100% | | not reliable; flagged in the app |

For Marine no model clearly beats repeating last year on monthly error; the Nov-Dec total is the more dependable figure.

## Files
| File | Purpose |
|---|---|
| `app.py` | Forecast page |
| `pages/1_Ask_the_Forecast.py` | Chatbot page |
| `forecasting.py` | Models, backtest, ranges |
| `insights.py` | The business-insight notes (computed from the data, nothing hard-coded) |
| `rag.py` | Knowledge base, retrieval, Groq call |
| `common.py` | Shared constants and loaders |
| `build_cache.py` | Re-computes `data/backtest_cache.csv.gz` and `data/forecast_cache.csv` |
| `data/monthly_by_dept.csv` | Monthly premium (BDT crore) by department, aggregated from the Collection Register |
| `test_app.py` | Headless smoke test of both pages |

## Run locally (Windows)
```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## The Groq API key (keep it secret)
- Locally the key lives in `.streamlit/secrets.toml` (`GROQ_API_KEY = "..."`). That file is listed in `.gitignore`, so git will never commit it.
- Do **not** write the key inside `.gitignore` itself: that file is committed and would publish it.
- Upload to GitHub with `git` (it respects `.gitignore`). If you use the GitHub website's drag-and-drop upload, leave out `.streamlit/secrets.toml`; the website does not read `.gitignore`.
- On Streamlit Community Cloud, open the app's **Settings > Secrets** and paste `GROQ_API_KEY = "..."`.
- If the key was ever shared in a chat or email, create a new one in the Groq console and replace it.

## Host it on Streamlit Community Cloud
1. Create a **private** GitHub repository and push this folder with git (without `secrets.toml`).
2. On share.streamlit.io choose **Create app**, pick the repo, branch `main`, main file `app.py`.
3. Add the key under **Settings > Secrets**, and restrict viewers to named company emails in **Share**.

The bundled data is aggregated company premium and report totals (no client or policy details). Keep the repository private
and check that company policy allows hosting it on a public cloud. Questions typed in the chat page are sent to Groq together with the matching data passages.

## Updating the data
Aggregate the Collection Register to month and department (columns `month, dept, premium_cr`), replace `data/monthly_by_dept.csv`,
update `DEFAULT_CUT` in `common.py` and `CUT` in `build_cache.py` and `rag.py`, then run `python build_cache.py`.
The report figures in `rag.py` (passages `report/...`) are typed in and need updating by hand.
