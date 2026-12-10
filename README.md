# Batch Stock Price Predictor
Authors: [Yoruba Secret](mugada.secret@ucdenver.edu), Antonio Torres
A research project that compares neural sequence models for **next-trading-day, cross-sectional stock-return prediction**. For each trading date, the system builds a 60-day feature window for each selected US equity and predicts that stock's next-day log return. Models are evaluated across the same universe, time splits, targets, and metrics.



## Table of Contents

- [Problem Statement](#problem-statement)
- [Motivation and Project Scope](#motivation-and-project-scope)
- [Methodology](#methodology)
- [Models](#models)
- [Data and Features](#data-and-features)
- [Training and Evaluation](#training-and-evaluation)
- [Repository Structure](#repository-structure)
- [Setup](#setup)
- [Running the Project](#running-the-project)
- [Optional News Pipeline](#optional-news-pipeline)
- [Current Status and Limitations](#current-status-and-limitations)
- [Ethical Considerations](#ethical-considerations)
- [Related Work](#related-work)
- [Acknowledgements/AI Use](#acknowledgementsai-use)

## Problem Statement

Many stock-prediction experiments formulate the task as a classification problem, such as predicting whether a stock or market index will rise or fall. This project investigates a related but different task: predicting a **continuous next-day return for multiple stocks at once**, then evaluating whether the model can correctly rank stocks within each trading day.

For a trading date \(t\), each ticker receives a sequence of up to 60 days of historical features. The model returns one scalar prediction per ticker:

\[
X_t \in \mathbb{R}^{N_t \times 60 \times 11}
\qquad\longrightarrow\qquad
\hat{y}_t \in \mathbb{R}^{N_t}
\]

where:

- \(N_t\) is the number of selected, eligible tickers on date \(t\).
- 60 is the historical window length.
- 11 is the current number of model input features.
- \(\hat{y}_{i,t}\) is the predicted log return from the close on date \(t\) to the next market trading date's close.

The primary target is `ret_next_1d_log`. The project proposal originally discussed a week-ahead prediction horizon; the current implementation instead uses a **one-trading-day horizon**.

## Motivation and Project Scope

The project explores whether sequence models can use the recent history of multiple stocks to produce useful **cross-sectional rankings**, rather than only classifying the direction of one stock or one market index. A second motivation is to investigate whether company-related news sentiment adds useful information to price- and volume-based features.

The current implementation focuses on:

1. Constructing a daily, multi-ticker dataset from historical US equity prices.
2. Creating a 60-observation feature window for each ticker and trading date.
3. Training and comparing several neural architectures against a Ridge regression baseline.
4. Measuring both return-prediction error and the quality of each day's cross-sectional ranking.
5. Providing an optional news-ingestion and sentiment-scoring pipeline for future price-plus-news experiments.

The goal is an empirical comparison, not a claim that one architecture or feature set is universally best.

## Methodology

The pipeline is organized into the following stages.

1. **Universe construction.** Candidate symbols and security metadata are obtained from NASDAQ Trader listings. The market-data module applies eligibility filters based on price, trading history, liquidity, and exchange.
2. **Market-data ingestion.** Historical adjusted OHLC prices and volume are downloaded through `yfinance` and stored as Parquet files.
3. **Panel construction.** Price history is joined with ticker metadata and (when supplied) daily news sentiment to form a long panel keyed by `(date, ticker)`.
4. **Target construction.** For every `(date, ticker)`, the target module finds the ticker's close on the next date in the shared market calendar and calculates the next-day simple and log return. Rows without an available next-day close are masked out of training and evaluation.
5. **Feature engineering.** Lagged returns, volatility, liquidity, and news-related variables are constructed for each ticker.
6. **Chronological splitting and normalization.** Data are divided into train, validation, and test periods. Feature means and standard deviations are fitted on the training split and then applied to all splits.
7. **Per-date batching.** Each DataLoader step contains one trading date and the selected tickers for that date. Each ticker's input contains its own 60-day history.
8. **Model training and comparison.** Models are trained with a masked mean-squared-error objective. Early stopping selects the checkpoint with the lowest validation loss.
9. **Evaluation and visualization.** Predictions are evaluated by daily Spearman rank correlation (IC), RMSE, and cross-sectional decile analysis.

### Configured time splits

The current `market_data/config.py` defines these date ranges:

| Split | Start | End |
|---|---|---|
| Train | 2016-01-04 | 2020-12-31 |
| Validation | 2021-01-04 | 2022-12-30 |
| Test | 2023-01-03 | 2026-12-31 |

These are chronological splits rather than random row-level splits. **Important:** `PURGE_DAYS = 5` is declared in the configuration, but the current `split_features()` implementation filters only by the date ranges above; it does not currently apply a five-day purge. The configured purge should not be assumed to be active.

## Models

Architectures are registered in `network/arch.py` and instantiated by name from the notebook's `MODEL_PLAN`.

| Model | Implementation | Role |
|---|---|---|
| Ridge | `network/baseline.py` | Non-neural regression baseline using the engineered tabular features. |
| GRU | `GRUForecaster` | Recurrent sequence baseline; registered but not active in the saved model plan. |
| CNN-GRU hybrid | `CNNRNNForecaster` | Convolutional feature extraction followed by a GRU; registered but not active in the saved model plan. |
| LSTM | `LSTMForecaster` | Recurrent sequence model. |
| Mamba-style model | `MambaForecaster` | Project implementation of a selective state-space-inspired sequence model. |
| KAN | `KANForecaster` | Kolmogorov-Arnold Network-style model with spline basis functions. |
| PatchTST | `PatchTSTForecaster` | Patch-based Transformer trained from scratch on this project's data. |
| iTransformer | `iTransformerForecaster` | Transformer that treats input variables as tokens. |
| Pretrained Hugging Face PatchTST | `HFPatchTSTRegressor` | Adapts the IBM Granite PatchTST checkpoint to the project's scalar-return regression task. |

The saved notebook's active `MODEL_PLAN` includes LSTM, Mamba-style, KAN, scratch PatchTST, iTransformer, and pretrained Hugging Face PatchTST. GRU and CNN-GRU are implemented and registered but commented out in that plan.

The pretrained PatchTST adapter loads `ibm-granite/granite-timeseries-patchtst` through the installed Hugging Face Transformers library, retains the pretrained encoder, and replaces the original forecasting head with a project-specific regression head. The adapter changes the context length and input-channel configuration to match the project's 60-step, 11-feature input. The resulting model is an experimental transfer-learning setup, not the original pretrained forecasting configuration.

## Data and Features

### Market data

- **Symbol listings and metadata:** NASDAQ Trader symbol directories and security metadata.
- **Historical market prices:** Yahoo Finance data accessed with `yfinance`.
- **Storage:** Parquet files, with DuckDB used by the I/O layer for table access.

The daily eligibility configuration uses a minimum adjusted close of USD 5, a 60-observation median dollar-volume threshold of USD 1 million, at least 60 historical observations, and an exchange allowlist. The daily universe can contain up to 1,000 eligible names. In the saved notebook, `TOP_N_TICKERS = 200` further selects the 200 tickers with the highest median 60-day dollar volume for the model experiment. Set it to `None` to use all tickers present in the panel.

### Current model inputs

`network/dataset.py` defines these 11 features:

| Feature | Description |
|---|---|
| `ret_1d_log_lag1` | Previous trading day's log return. |
| `ret_1d_log_lag2` | Log return lagged by two trading days. |
| `ret_1d_log_lag3` | Log return lagged by three trading days. |
| `ret_1d_log_lag5` | Log return lagged by five trading days. |
| `ret_1d_log_lag10` | Log return lagged by ten trading days. |
| `vol_20d` | 20-observation rolling volatility feature. |
| `log_dollar_vol_60d` | Log of the 60-observation median dollar volume. |
| `sent_mean_news` | Mean news sentiment score for the ticker/date. |
| `sent_count_news` | Number of news items associated with the ticker/date. |
| `days_since_news_capped` | Days since news, capped at 20. |
| `has_news` | Indicator for whether news is present. |

The current primary label is `ret_next_1d_log`. Other targets (simple return, cross-sectional percentile rank, and market-adjusted excess return) are also constructed and stored, but they are not the primary target used by the current model dataset.

### Optional news data

The repository includes an optional news pipeline that can adapt the Hugging Face `Brianferrell787/financial-news-multisource` dataset, associate articles with tickers, score headlines with VADER, and aggregate sentiment into the daily panel. News is assigned to a trading day using the configured previous-close-to-current-close window.

**News is not enabled in the saved notebook pipeline by default.** The `hf` and `news` stages are commented out in the pipeline stage list, and the recorded notebook run reports 0% news coverage. Consequently, the saved baseline experiment should be treated as a price/volume experiment with empty/defaulted news inputs, not as evidence that news sentiment improved performance.

## Training and Evaluation

### Training

- Optimizer: Adam.
- Default training budget: up to 30 epochs.
- Early stopping: patience of 8 validation-loss checks.
- Objective: masked mean squared error on `ret_next_1d_log`.
- Checkpoints: saved under `data/models/` and loaded automatically when the corresponding checkpoint already exists.
- Normalization: per-feature mean and standard deviation fitted on training data only.

The training loop masks rows whose next-market-day target is unavailable. It restores the model state with the lowest validation loss before producing validation and test predictions.

### Metrics

- **Information Coefficient (IC):** Spearman rank correlation between predictions and realized returns, calculated separately for each date. The reported mean IC is the average across dates where the correlation is defined.
- **RMSE:** Root mean squared error over valid prediction/target rows.
- **Decile analysis:** Each day's eligible predictions are divided into ten cross-sectional groups; average realized return is computed for each group.
- **Top-minus-bottom spread:** The average realized return difference between the highest- and lowest-prediction deciles is tracked over time.

The notebook also generates training curves, rolling IC plots, IC summaries, decile-spread charts, prediction calibration/distribution plots, model-comparison plots, and a latest-date prediction ranking visualization. The decile and cumulative-spread plots are research diagnostics; they do not include transaction costs, short-borrow costs, slippage, market impact, or execution constraints.

## Repository Structure

```text
.
├── project_notebook.ipynb       # Main data, training, evaluation, and experiment workflow
├── requirements.txt             # Pinned Python dependencies
├── market_data/
│   ├── config.py                # Paths, schemas, dates, universe, and target settings
│   ├── ingest.py                # Symbol metadata and historical price ingestion
│   ├── build.py                 # Tradeable universe, feature panel, and targets
│   ├── io.py                    # Parquet/DuckDB-backed table I/O
│   └── validate.py              # Data, timestamp, and leakage checks
├── news_data/
│   ├── fetch.py                 # Optional Hugging Face news data fetch
│   ├── adapter.py               # News dataset schema adapter
│   ├── score.py                 # VADER headline sentiment scoring
│   ├── run.py                   # News adaptation and scoring pipeline
│   └── scraper.py               # Web-scraping utilities
├── network/
│   ├── arch.py                  # Model implementations and architecture registry
│   ├── baseline.py              # Ridge regression baseline
│   ├── dataset.py               # Feature engineering, windows, and DataLoaders
│   ├── train.py                 # Training, early stopping, and checkpoints
│   └── evaluate.py              # Predictions and evaluation metrics
├── figures/                     # Project figures used during development
└── data/                        # Generated locally; not included in the source tree
    ├── raw/
    ├── meta/
    ├── panel/
    ├── targets/
    └── models/
```

## Setup

The project is developed for **Python 3.13.17**. The saved notebook was run with a CUDA-enabled PyTorch installation (`torch==2.15.0+cu134`) and Transformers (`transformers==5.24.0`). CUDA is optional in the code: the notebook selects `cuda` when available and otherwise falls back to CPU, although training will be slower on CPU.

The repository pins its dependencies in `requirements.txt`. In an environment with the matching CUDA 13.4 PyTorch wheel index configured, install with:

```bash
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu134
```

If PyTorch is already installed and working with your GPU, verify the installed versions before reinstalling or changing the PyTorch build. Do not replace a working CUDA-specific installation just to rerun the notebook.

## Running the Project

1. Clone the repository and open `project_notebook.ipynb` in Jupyter.
2. Activate the Python environment containing the pinned dependencies.
3. Run the notebook from the beginning. The setup cell reloads the local packages and checks GPU availability.
4. The data pipeline creates the required `data/` directories and downloads/builds missing tables. Existing price, panel, and target files are reused when present.
5. Review `TOP_N_TICKERS`, `WINDOW`, and `DEVICE` in the notebook's configuration cell before building the model data.
6. Run the feature preparation, DataLoader, Ridge baseline, model training, and evaluation cells.

The notebook's current defaults are:

```python
TOP_N_TICKERS = 200
WINDOW = 60
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
```

The first market-data build can be large and may take substantial time. `yfinance` downloads can fail or be rate-limited for individual symbols; check the generated data and validation output before interpreting model results.

### Checkpoints and retraining

Neural checkpoints are written to `data/models/<checkpoint_name>.pt`. The training/evaluation function loads an existing checkpoint instead of retraining it. To force a new run for a model, delete only that model's checkpoint before executing the training cell again. The normalizer is stored separately as `data/models/normalizer.parquet`.

## Optional News Pipeline

The news pipeline is available but disabled in the saved notebook's default `stages` list. To enable it:

1. Provide a Hugging Face access token through the `HF_TOKEN` environment variable. Do not commit tokens to the repository. The fetch module also recognizes `HUGGINGFACE_TOKEN` and `HUGGING_FACE_HUB_TOKEN`.
2. In the notebook pipeline cell, enable the `hf` and `news` stages by uncommenting the corresponding entries:

   ```python
   stages = [
       ("prices", ensure_prices),
       ("metadata", ensure_metadata),
       ("universe", ensure_universe),
       ("hf", ensure_hf_shards),
       ("news", ensure_news),
       ("panel", ensure_panel),
       ("targets", ensure_targets),
   ]
   ```

3. Rebuild the panel and feature data after news ingestion so that the sentiment columns contain the newly aggregated values.

The default sentiment scorer is VADER and scores headline polarity on a range from -1 to +1. Sentiment scoring is a simple baseline, not a financial-domain language model; it can miss context, sarcasm, entity ambiguity, and event-specific meaning.

## Current Status and Limitations

- The project is an experimental research implementation, not a production forecasting or automated trading system.
- The current saved notebook predicts the next trading day's return, not the week-ahead price path described in the initial proposal.
- The optional news pipeline is not active in the saved notebook run; the recorded feature preparation reports 0% news coverage.
- The five-day purge is declared in configuration but is not currently enforced by the feature split function.
- The universe is built from symbol listings and metadata available at data-ingestion time. It is not a guaranteed point-in-time historical constituent universe; delisted-stock omissions and survivorship bias are possible.
- Historical market-data providers can revise data, omit symbols, impose rate limits, or change their API behavior. Re-run validation after refreshing data.
- The pretrained Hugging Face PatchTST checkpoint was not pretrained specifically on equity returns. Its transfer to this task must be evaluated empirically.
- The current models predict one scalar per ticker/day. They do not model a portfolio's execution, capital allocation, market impact, or risk limits.
- A positive validation or test IC on one historical period is not proof of a persistent tradable signal.

## Ethical Considerations

This project uses market and company-related information rather than personal investor profiles. Nevertheless, financial prediction tools can influence decisions and create harm when uncertain outputs are presented as reliable forecasts.

- **No investment advice:** Predictions are experimental model outputs, not personalized recommendations to buy, sell, or hold securities.
- **Uncertainty and risk:** Financial returns are noisy and regime-dependent. Model error, data gaps, and unexpected events can make predictions unreliable.
- **Bias in coverage:** Liquidity filters, exchange eligibility, current symbol listings, and the selected top-200 subset emphasize larger and more actively traded securities. Results should not be generalized to all public companies or asset classes.
- **Look-ahead and survivorship bias:** The project includes timestamp and target checks, but those checks cannot eliminate every source of data leakage. In particular, the current universe is not guaranteed to reconstruct historical membership, and the configured purge is not yet applied.
- **News quality:** News datasets can contain duplicates, incorrect ticker associations, delayed timestamps, or misleading content. Sentiment scores can reflect errors in the source text or in the scoring model.
- **Data handling:** Do not commit API tokens, raw datasets, or locally generated model checkpoints. Follow the terms of the market-data and news-data providers when downloading, storing, or redistributing data.

## Related Work

The project proposal identified research on stock-market prediction, machine-learning methods, and image-based financial modeling. The following works provide background for those topics and for the sequence architectures implemented here.

### Financial prediction and sentiment

- Ayyildiz, N., & Iskenderoglu, O. (2024). [How effective is machine learning in stock market predictions?](https://doi.org/10.1016/j.heliyon.2024.e24123). *Heliyon, 10*(2), e24123. Compares machine-learning classifiers for predicting the direction of major stock-market indices. This provides a comparison point for the project's choice to predict continuous ticker-level returns instead of index direction classes.
- Rouf, N., Malik, M. B., Arif, T., Sharma, S., Singh, S., Aich, S., & Kim, H.-C. (2021). [Stock Market Prediction Using Machine Learning Techniques: A Decade Survey on Methodologies, Recent Developments, and Future Directions](https://doi.org/10.3390/electronics10212717). *Electronics, 10*(21), 2717. Surveys machine-learning approaches, data types, and evaluation practices used in stock-market prediction.
- Sezer, O. B., & Ozbayoglu, A. M. (2018). [Algorithmic financial trading with deep convolutional neural networks: Time series to image conversion approach](https://doi.org/10.1016/j.asoc.2018.04.024). *Applied Soft Computing, 70*, 525-538. Converts financial indicators into images and formulates market prediction as a Buy/Sell/Hold classification task.

### Sequence-model architectures

- Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023). [A Time Series Is Worth 64 Words: Long-term Forecasting with Transformers](https://arxiv.org/abs/2211.14730). *International Conference on Learning Representations (ICLR).* Introduces PatchTST's patch-based tokenization and channel-independent Transformer design.
- Liu, Y., Hu, T., Zhang, H., Wu, H., Wang, S., Ma, L., & Long, M. (2024). [iTransformer: Inverted Transformers Are Effective for Time Series Forecasting](https://arxiv.org/abs/2310.06625). *International Conference on Learning Representations (ICLR).* Treats individual variates as tokens so attention can model cross-variate relationships.
- Gu, A., & Dao, T. (2023). [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752). Introduces selective state-space sequence modeling; the project includes a small Mamba-style implementation for experimental comparison.
- Liu, Z., Wang, Y., Vaidya, S., Ruehle, F., Halverson, J., Soljačić, M., Hou, T. Y., & Tegmark, M. (2024). [KAN: Kolmogorov-Arnold Networks](https://arxiv.org/abs/2404.19756). Introduces learnable spline-based edge functions as an alternative to conventional MLP layers.

These works motivate the model families but do not establish that the architectures will transfer successfully to cross-sectional equity-return prediction. That is what the experiments in this repository investigate.

## Acknowledgements/AI Use

- [Yahoo Finance](https://finance.yahoo.com/) and the [`yfinance`](https://pypi.org/project/yfinance/) project for the market-data access interface.
- [NASDAQ Trader](https://www.nasdaqtrader.com/) for symbol-listing information.
- [Hugging Face](https://huggingface.co/) for pretrained model and dataset distribution.
- The authors and maintainers of the research architectures and libraries cited above.

### Local Models
`frob/kat-coder-v2.5-dev` and `qwen2.5-coder:3b` (code monkeys)

### Cloud Models
`DeepSeek-V4.1-Flash` - Financial Research 
