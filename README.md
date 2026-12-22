# wti_xgb_intraday

Angel One SmartAPI → XGBoost purged walk-forward meta-labeling pipeline for intraday MCX Crude Oil Mini (`CRUDEMINI` / `CRUDEOILM`) — with non-MCX isolation support for NSE equities (e.g., `RELIANCE-EQ`).

## Repository Structure

- [`config/config.py`](config/config.py) — Centralized configuration, session rules (IST/US DST), MCX rollover calendar, US holiday-aware EIA blackout helpers, friction presets, validation, and `PipelineConfig` dataclass.
- [`model/pipeline.py`](model/pipeline.py) — End-to-end 8-cell Colab-compatible pipeline:
  1. Setup & Imports
  2. Angel One SmartAPI Auth & Scrip Master
  3. Fetch, Stitch, MCX Rollover Audit, Macro Cache (`CL=F`, `USDINR=X`) & OHLCV Validation
  4. Causal Roll Adjustment, Stationary Side-Aligned Features, Pluggable Primary Signal Registry, Session/EIA/DTE Masks, Triple-Barrier / Return / EV Targets & Future-Perturbation Leakage Check
  5. Purged Expanding / Rolling Walk-Forward Fold Builder
  6. Train-Only Feature Guard & Pruning, Normalized Uniqueness (+ Optional Recency) Weights, Constrained Inner-Train-CV Optuna & Non-Degeneracy Audit
  7. 1-to-1 Backtester, Guarded Calibration, Train-OOF ECDF Threshold Stabilization (`train_ecdf_shrunk`) & `NO_TRADE` Gate
  8. Walk-Forward OOS Evaluation, Pre-ML Base Entry Audits, 3-Way Benchmarks, 5-Quintile Table, DSR, Honest Alpha Stop-Gate & Closed-Candle Trade-Desk Engine

## Key Safeguards

- **Zero Lookahead:** Automated future-perturbation leakage check across features, internal helpers, `_primary_side`, and `_atr_14`.
- **Dimensionless & Side-Aligned:** All features and primary rules are scale-invariant; raw unsigned directional features are excluded from the meta-model feature pool.
- **Purged Walk-Forward & Small-N Protection:** Strict bar-position embargo gaps (`purge_bars >= 3 × horizon_bars`), `train_eff_weighted_n < 600` capacity caps, raw calibration lock when `min n_val < 150`, and no Val early stopping.
- **Explicit Friction & Safety Interlocks:** Supports linear futures (`6.0 bps` one-way), options proxy (`5.1 bps` one-way), and exact INR fee conversion (`--round-trip-inr 80`). Keeps `live_trading_authorized = False` until all OOS stop-gates pass.

## Quick Start (CLI / Colab)

```bash
# 1. Compare all pluggable causal primary strategies before ML training
python model/pipeline.py --live --compare-primary-rules \
  --exchange MCX --symbol CRUDEMINI --interval THIRTY_MINUTE \
  --target-mode binary_return --horizon 8 --primary-cooldown 3 --round-trip-inr 80 \
  --artifacts-dir ./artifacts_30m_compare_rules

# 2. Run purged walk-forward meta-labeling pipeline (expanding or rolling)
python model/pipeline.py --live \
  --exchange MCX --symbol CRUDEMINI --interval THIRTY_MINUTE \
  --target-mode binary_return --horizon 8 \
  --primary-strategy pullback_trend --primary-cooldown 3 \
  --threshold-mode train_ecdf_shrunk --wf-mode rolling \
  --friction-regime opt_proxy --round-trip-inr 80 \
  --artifacts-dir ./artifacts_30m_br_h8_pullback_rol

# 3. Offline synthetic smoke test (no SmartAPI credentials required)
python model/pipeline.py \
  --exchange MCX --symbol CRUDEMINI --interval THIRTY_MINUTE \
  --target-mode binary_return --horizon 8 --no-optuna \
  --artifacts-dir ./artifacts_offline_smoke
```

## Disclaimer

For quantitative research and paper/shadow validation only. Not financial advice. Always verify live broker credentials via environment variables (never commit secrets).
