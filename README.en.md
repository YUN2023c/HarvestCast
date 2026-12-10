# HarvestCast — Long-Horizon Agricultural Commodity Price Forecasting

[中文](README.md) · English

**The problem.** Deciding what a crop will fetch at harvest usually comes down to a gut number — no stated basis, no way to review it later. "What will this variety be worth next autumn?" stays a vague question.

**HarvestCast** turns that vague question into a checkable probability range (MIT licensed):

- **A range, not a point** — given a variety and a starting month, it returns an 80% price range for the harvest window 6–12 months ahead, plus an up/down probability.
- **Three-model ensemble** — seasonal baseline + SARIMAX + gradient-boosted trees, weighted by rolling-origin backtest error. The interval combines within-model variance and between-model disagreement.
- **LLM extracts, never predicts** — the language model only turns public reports into fundamentals with source URLs and verbatim quotes; prices come from reproducible math models.
- **Sanity checks before output** — nine classes of economic checks (price band, interval width, probability bounds, far-month deviation, seasonal shape, scenario monotonicity, MASE, data quality, sample length). If it cannot beat a naive seasonal baseline, it says so.
- **22 varieties out of the box** — cereals, oils & oilseeds, softs, fresh produce. First run pulls real market data; if both data channels fail it stops with an error instead of inventing numbers.
- **Zero runtime dependencies** — pure Python standard library, no database, no GPU. On Windows, double-click `start.bat`.

[![License: MIT](https://img.shields.io/badge/License-MIT-276B56.svg)](./LICENSE)
[![Wiki](https://img.shields.io/badge/docs-Wiki-4E9C80.svg)](https://github.com/YUN2023c/HarvestCast/wiki)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](https://www.python.org/)
[![Runtime deps](https://img.shields.io/badge/runtime%20deps-0-brightgreen.svg)](./requirements-optional.txt)

## Quick start

```bash
git clone https://github.com/YUN2023c/HarvestCast.git
cd HarvestCast
python -m src.cli init                      # fetch initial market data for all 22 varieties
python -m src.cli predict --variety corn    # train + backtest + forecast
python -m src.cli serve                     # http://127.0.0.1:8848
```

First run takes a few minutes because it downloads real daily quotes (Sina channel, plain `urllib`). No offline network? Use `python -m src.cli init --allow-demo` to generate clearly-labelled synthetic data for a walkthrough.

Optional acceleration (all fall back to built-in implementations when missing): `pip install -r requirements-optional.txt` → statsmodels, LightGBM, AKShare.

## What it is

HarvestCast is a long-horizon price forecasting system for agricultural commodities. The target is the average price of the harvest window (which often spans 2–3 months), not a single day's close — that is the number procurement and marketing decisions actually use.

| Dimension | Value |
|---|---|
| Forecast target | Monthly average over the harvest window |
| Horizons | 6 / 9 / 12 months |
| Frequency | Monthly (tick and daily high-frequency data are out of scope) |
| Output | Price interval + up/down probability + three scenarios + validation verdict |
| Runtime dependencies | 0 (Python ≥ 3.9 standard library) |
| Front end | Single-file HTML, desktop + mobile |

## Supported varieties (22)

| Category | Varieties |
|---|---|
| Cereals | Corn (C), Corn Starch (CS), Japonica Rice (RR), Late Indica (LR), Early Indica (RI), Wheat (WH) |
| Oils & oilseeds | Soybean No.1 (A), Soybean No.2 (B), Soybean Meal (M), Soybean Oil (Y), Palm Oil (P), Rapeseed Meal (RM), Rapeseed Oil (OI), Rapeseed (RS), Peanut (PK) |
| Softs | White Sugar (SR), Cotton (CF), Natural Rubber (RU) |
| Fresh produce | Apple (AP), Jujube (CJ), Lean Hog (LH), Egg (JD) |

Add a variety by appending one entry to `config/varieties.json`, then `python -m src.cli init --variety <id>`.

## How it works

```text
LLM structured extraction → data cleaning & alignment → forecasting models → economic validation
```

**Three hard rules.** 1) The LLM never predicts prices; any extraction containing price targets is rejected. 2) Prices come only from math models. 3) Every result must pass economic sanity checks — no silent pass.

**No look-ahead, three gates.** Factors are visible only after their publication date; every rolling statistic is expanding (backward-looking); training and backtest splits are strictly time-prefixed. A unit test tampers with the last price and asserts historical features are unchanged.

**Models.** Seasonal baseline (12-month causal moving average + calendar-month index + damped extrapolation) · SARIMAX (AR + seasonal AR@12 + lagged exogenous, BIC order selection) · GBDT (direct multi-step, one model per horizon, interval from a held-out 25% tail).

**Ensemble.** Weights ∝ 1/MSE from rolling-origin backtests, computed only from folds before each origin, floored at 5%.

**Scenarios.** Structural elasticity estimated by OLS on supply/demand indices plus month dummies, with the sign constraint βs < 0 < βd. If elasticity cannot be estimated, no scenarios are emitted — no invented coefficients.

**Validation matrix.** price band · interval width · probability bounds · far-month deviation · seasonal shape · scenario monotonicity · MASE vs seasonal naive · data quality · sample length.

## Data sources and licensing

| Data | Source | Status |
|---|---|---|
| Market quotes (default) | Sina Finance futures daily K-line, fetched with the standard library | No commercial licence; research and demo use only |
| Market quotes (fallback) | AKShare (MIT code) | Upstream data terms must be checked per source |
| Fundamentals | LLM extraction + human review | Each record stores `source_url` and a verbatim quote |
| Demo data | Generated by script | Walkthrough only, never for real decisions |

**Code licence ≠ data licence.** The repository ships no real market data; `init` fetches it on your machine. Commercial use of the data requires your own authorization.

## Honest limitations

- Front-month continuous series are not roll-adjusted, so contract rollover gaps remain in the monthly series.
- Monthly samples are small (10 years ≈ 120 points); long-horizon intervals are wide by nature.
- Structural breaks (policy shifts, disease outbreaks) are not modelled.
- Monthly agricultural prices over long horizons are close to a random walk; several varieties will keep reporting "MASE ≥ 1". That is the system telling the truth, not a bug.

## FAQ

**Does it place trades?**
No. It outputs probability ranges, not signals; there is no position sizing, risk control or execution, and backtests exclude slippage and fees.

**Do I need an API key?**
No. Manual mode exports a prompt you can paste into any web-enabled model, then imports the JSON back; the validation pipeline is identical.

**What if the network is unavailable?**
`init` prints the failure reason for both channels and exits without writing fake data. Retry later, or use `--allow-demo` for synthetic data.

**How accurate is it?**
Treat it as a probability range with a stated basis. Every result carries per-check verdicts, and the system reports when it fails to beat a naive seasonal baseline.

**Is there a UI?**
Yes — `python -m src.cli serve`, or `start.bat` on Windows. All interface data comes from the local API; with no service running it shows an explicit connection error rather than stale numbers.

## Repository layout

```text
config/varieties.json      # 22 varieties: exchange, ticker, harvest months, contract cycle, price band
prompts/                   # one prompt template + JSON Schema
src/core/                  # numerics, month arithmetic, config
src/data/                  # ingestion (Sina / AKShare / demo), cleaning, features
src/llm/                   # prompt rendering, schema + business validation, API client
src/models/                # seasonal, SARIMAX, GBDT, ensemble, rolling backtest
src/econ/                  # elasticity, nine-check validator
src/server.py, src/cli.py  # local HTTP API + CLI
web/index.html             # single-file front end
tests/                     # 42 unit tests
llms.txt, llms-full.txt    # machine-readable index and full-document bundle
```

## Links

- Chinese README: [README.md](README.md)
- Wiki (quick start, usage, CLI, methodology, data sources, FAQ): <https://github.com/YUN2023c/HarvestCast/wiki>
- Architecture and forecast JSON schema: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Data sources and licensing: [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md)

## License

Code is MIT licensed. Third-party components and data-source terms: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
