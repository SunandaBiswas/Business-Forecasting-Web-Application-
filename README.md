# GDIPLC Business Forecast

Premium and claims analysis and forecasting for Green Delta Insurance PLC, as a seven-page Streamlit app:

| Page | What it does |
|---|---|
| **All Business** (`all_business.py`, launched via `app.py`) | Forecast of monthly premium by the best of 7 models (Holt-Winters, SARIMA, Ridge, MLP, ...), Nov 2026 to Dec 2027, with an insight note under every chart |
| **Premium vs Claims** | Yearly premium vs claims paid, profit/(loss), claims ratio; top payers and claimants each year; client profitability; concentration; large clients gone quiet |
| **Client Outlook** | Which clients will pay / claim most in the coming months (the report's growth-rate method, per client), with the best model's forecast for the whole line as a cross-check |
| **Claims Forecast Models** | Forecast of monthly claims paid by the best of 7 models (e.g. SARIMA, Ridge regression) and the projected yearly claims ratio |
| **Growth-Rate vs Forecast Models** | The report's Nov-Dec method (New / Existing, two bases, mid-point) beside the best model's forecast (e.g. Holt-Winters ETS) |
| **Excel Report Builder** | Pick business lines and sections, download a formatted Excel report (native charts, live formulas, insight notes) |
| **Ask the Forecast** | Chatbot (RAG + Groq LLM) that answers plain-English questions from the app's own data |

Every analysis page and the report builder can run on the **bundled registers** or on **newer registers uploaded in the sidebar**
(the management-report workbook with `Collection_Register` and `Claim_Register` sheets, or the two registers as xlsx/csv files).
The analysis reproduces the *Marine Management Report - Premium vs Claims* workbook figure for figure, for any business line.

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

## Claims forecasts (ML)
Claims are far lumpier than premium: single months miss by 45-90% even for the best model (Motor is best, ~44%). The app therefore
scores models on multi-month totals too, shows the 80% range, and flags the lines (Engineering, Aviation) where claims are too rare to forecast.

## Differences from the Excel workbook
- **Method-1 claims growth cell is blank.** `3.Calc_Clients!C2` (named `mGCa`) is empty, so the workbook applies 0% instead of the
  Marine-wide -28.6%. Its Marine top-5 claims outlook (8.35 Cr) becomes about 7.1 Cr when corrected. The app can reproduce either.
- **Extreme claims growth.** In lines with a few very large 2026 losses (Fire: +233%), the method multiplies every client's past claims
  by that growth. The app warns and offers a cap.
- IAR (industrial all risks) claims are counted under Fire, as IAR premium is.

## Files
| File | Purpose |
|---|---|
| `app.py` | Entry point (sidebar page names) |
| `all_business.py` | All Business forecast page |
| `pages/1_Premium_vs_Claims.py` ... `pages/6_Ask_the_Forecast.py` | The other pages |
| `registers.py` | Reads the Collection / Claim registers (workbook, xlsx or csv) and aggregates them by month, department, status and client |
| `analysis.py` | Premium-vs-claims analysis, top clients, client outlook, growth-rate method, auto-written insights |
| `excel_report.py` | The Excel report builder |
| `prepare_data.py` | Rebuilds the bundled register aggregates from the workbook |
| `forecasting.py` | Models, backtest, ranges |
| `insights.py` | The business-insight notes (computed from the data, nothing hard-coded) |
| `rag.py` | Knowledge base, retrieval, Groq call |
| `common.py` | Shared constants and loaders |
| `build_cache.py` | Re-computes the premium and claims backtests and forecasts in `data/` |
| `data/monthly_by_dept.csv` | Monthly premium (BDT crore) by department |
| `data/premium_client_monthly.csv.gz`, `data/claims_client_monthly.csv.gz` | Monthly premium / claims by department, status and client (largest 400 payers and 200 claimants per line; the rest pooled) |
| `test_app.py` | Headless smoke test of every page |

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

The bundled data is aggregated (no policy-level rows), but it **does include client (group) names with their monthly premium and
claims**, which is commercially sensitive. Keep the repository private
and check that company policy allows hosting it on a public cloud. Questions typed in the chat page are sent to Groq together with the matching data passages.

## Updating the data
Either upload the new registers in any page's sidebar (nothing to install; ML is retrained live), or refresh the bundled data:
```
python prepare_data.py "GDIPLC_Marine_Management_Report.xlsx"
python build_cache.py
```
If the premium cut-off month moves, update `DEFAULT_CUT` in `common.py` and `CUT` in `build_cache.py` and `rag.py` first.
The report figures in `rag.py` (passages `report/...`) are typed in and need updating by hand.
