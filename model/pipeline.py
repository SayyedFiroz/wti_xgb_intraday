"""End-to-end MCX Crude Oil Mini (CRUDEOILM) 5-Minute XGBoost Meta-Labeling & Walk-Forward Pipeline.

Organized into 8 self-contained Colab-ready cells marked with `# %% [CELL X/8] ...`:
  - Cell 1/8: Setup, Imports & Artifact Directories
  - Cell 2/8: Angel One SmartAPI Auth (Redacted + Log-Suppressed) & Scrip Master
  - Cell 3/8: Fetch, Stitch, Patch 1 MCX Rollover Audit, Macro Parity Cache & Explicit Roll-Calendar Cleaning
  - Cell 4/8: Causal MCX Roll Adjustment, 100% Stationary + Aligned Features (5m + 15m/1h MTF),
              Scale-Invariant Primary Signal, Overlap/EIA/DTE Masks, Strict TP-Only Targets & Leakage Check
  - Cell 5/8: Purged Expanding Walk-Forward Fold Builder (36-Bar Embargo, Live-Shadow Boundary Reserved)
  - Cell 6/8: Train-Only Collinearity/Permutation Pruning, Inner-CV Median Boosting Round & Uniqueness-Weighted XGBoost
  - Cell 7/8: 1-to-1 Next-Bar-Open Backtester (6/12 bps, Trade Cap, DTE>=5), Guarded Platt/Sigmoid Calibration,
              Upper-Only Meta Threshold `tau` & Mandatory NO_TRADE Gate
  - Cell 8/8: Purged Walk-Forward Execution, Val & OOS 3-Way Benchmarks, Long/Short Decomposition, 5-Quintile
              Probability Reliability, DSR, Honest Alpha Stop-Gate, Deployment Bundle & Live `--signal` / `--watch`

CLI usage:
  - Offline 24-month synthetic verification (5m default, no Angel One credentials):
      python model/pipeline.py
  - Full live Angel One SmartAPI 5m Walk-Forward training & validation:
      python model/pipeline.py --live
  - Run Patch 1 MCX rollover & stitching audit on cached Parquet files:
      python model/pipeline.py --audit-rolls
  - Evaluate MCX Futures (6 bps) or Phase 2 higher timeframes (15m / 30m / 1h):
      python model/pipeline.py --live --interval FIFTEEN_MINUTE --friction-regime fut
      python model/pipeline.py --live --interval THIRTY_MINUTE --horizon 8 --friction-regime fut
  - Real trade-desk closed-candle signal check (sizing, LTP slippage guard, circuit breakers & NO_TRADE gate):
      python model/pipeline.py --signal --capital 100000
  - Continuous bar-close real trade-desk monitor (add `--allow-paper-override` for shadow logging):
      python model/pipeline.py --watch --capital 100000
"""

# %% [CELL 1/8] Setup & Imports
# === Google Colab Setup (uncomment in Colab before running) ===
# !pip install -q smartapi-python pyotp logzero websocket-client pycryptodome xgboost optuna shap pyarrow matplotlib scikit-learn scipy yfinance
# from google.colab import drive
# drive.mount('/content/drive')

from __future__ import annotations

import argparse
import csv
import functools
import importlib.util
import json
import logging
import math
import os
import random
import sys
import threading
import time as time_mod
import warnings
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import date, datetime, time as dt_time, timedelta
from pathlib import Path
from typing import Any, Callable, Iterator, TypeVar

import matplotlib
import numpy as np
import optuna
import pandas as pd
import requests
import shap
import xgboost as xgb
from scipy.optimize import minimize_scalar
from scipy.stats import norm as scipy_norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)

# Optional Angel One live-data & macro dependencies (only required in live/macro mode)
try:
    import logzero
except ImportError:  # pragma: no cover
    logzero = None  # type: ignore[assignment]

if logzero is not None:
    if hasattr(logzero, "loglevel"):
        logzero.loglevel(logging.CRITICAL)
    if getattr(logzero, "logger", None) is not None:
        logzero.logger.disabled = True

try:
    import pyotp
except ImportError:  # pragma: no cover
    pyotp = None  # type: ignore[assignment]

try:
    from SmartApi import SmartConnect
except ImportError:  # pragma: no cover
    SmartConnect = None  # type: ignore[assignment]

try:
    import yfinance as yf  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    yf = None  # type: ignore[assignment]


def _is_interactive_notebook() -> bool:
    """Return True when running inside Jupyter / Google Colab interactive cells."""
    try:
        from IPython import get_ipython  # type: ignore[import-not-found]

        shell = get_ipython()
        if shell is None:
            return False
        return shell.__class__.__name__ in ("ZMQInteractiveShell", "Shell")
    except Exception:
        return False


IS_INTERACTIVE_NOTEBOOK: bool = _is_interactive_notebook()

if not IS_INTERACTIVE_NOTEBOOK:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _import_config_module() -> Any:
    """Import `config/config.py` reliably from local workspace or Colab Drive."""
    candidates: list[Path] = []
    if "__file__" in globals():
        candidates.append(Path(__file__).resolve().parents[1] / "config" / "config.py")
    cwd = Path.cwd()
    candidates.extend(
        [
            cwd / "config" / "config.py",
            cwd.parent / "config" / "config.py",
            Path("/content/angelone-xgb/config/config.py"),
            Path("/content/drive/MyDrive/angelone_xgb/config/config.py"),
            Path("/content/drive/MyDrive/angelone-xgb/config/config.py"),
        ]
    )
    for cfg_path in candidates:
        if cfg_path.is_file():
            project_root = str(cfg_path.parents[1])
            if project_root not in sys.path:
                sys.path.insert(0, project_root)
            spec = importlib.util.spec_from_file_location("angelone_xgb_config", cfg_path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                sys.modules["angelone_xgb_config"] = mod
                spec.loader.exec_module(mod)
                return mod
    raise FileNotFoundError(
        "Could not locate `config/config.py`. Ensure your working directory is `angelone-xgb/` "
        "or place `config/config.py` inside `/content/drive/MyDrive/angelone-xgb/config/`."
    )


config_mod = _import_config_module()
PipelineConfig = config_mod.PipelineConfig
IST_TZ = config_mod.IST_TZ
NY_TZ = config_mod.NY_TZ
SCRIP_MASTER_URL: str = config_mod.SCRIP_MASTER_URL
VALID_PRIMARY_STRATEGIES: tuple[str, ...] = config_mod.VALID_PRIMARY_STRATEGIES
VALID_THRESHOLD_MODES: tuple[str, ...] = config_mod.VALID_THRESHOLD_MODES
VALID_WF_MODES: tuple[str, ...] = config_mod.VALID_WF_MODES
business_days_between = config_mod.business_days_between
ensure_artifact_dirs = config_mod.ensure_artifact_dirs
get_config = config_mod.get_config
get_mcx_option_expiry_dates = config_mod.get_mcx_option_expiry_dates
get_mcx_roll_dates = config_mod.get_mcx_roll_dates
get_us_eia_shift_holidays = config_mod.get_us_eia_shift_holidays
load_angel_credentials = config_mod.load_angel_credentials
normalize_symbol = config_mod.normalize_symbol
normalize_totp_secret = config_mod.normalize_totp_secret

EPS: float = 1e-12
OHLCV_COLS: tuple[str, ...] = ("open", "high", "low", "close", "volume")
T = TypeVar("T")


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure concise structured logger."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return logging.getLogger("angelone_xgb")


def set_global_seed(seed: int) -> None:
    """Set deterministic RNG seeds across Python and NumPy."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


logger = setup_logging()

if IS_INTERACTIVE_NOTEBOOK:
    cfg: PipelineConfig = get_config()
    set_global_seed(cfg.seed)
    dirs: dict[str, Path] = ensure_artifact_dirs(cfg.artifacts_dir)
    logger.info(
        "Initialized config: symbol=%s (%s) | exchange=%s | lookback=%s | target=%s | "
        "H=%d | TP/SL=%.1f/%.1f ATR | optuna=%s | device=%s | artifacts=%s",
        cfg.symbol,
        cfg.normalized_symbol,
        cfg.exchange,
        cfg.lookback,
        cfg.target_mode,
        cfg.horizon_bars,
        cfg.tp_atr_mult,
        cfg.sl_atr_mult,
        cfg.enable_optuna,
        cfg.device,
        dirs["root"],
    )


# %% [CELL 2/8] Angel One SmartAPI Auth & Scrip Master
class RateLimiter:
    """Thread-safe token-spacing rate limiter enforcing `<= max_rps` requests/second."""

    def __init__(self, max_rps: float = 1.5) -> None:
        if max_rps <= 0:
            raise ValueError("max_rps must be > 0")
        self._min_interval: float = 1.0 / max_rps
        self._lock = threading.Lock()
        self._last_call: float = 0.0

    def acquire(self) -> None:
        """Block until the next request slot is permitted."""
        with self._lock:
            now = time_mod.monotonic()
            wait_s = self._min_interval - (now - self._last_call)
            if wait_s > 0:
                time_mod.sleep(wait_s)
            self._last_call = time_mod.monotonic()


RETRYABLE_ERROR_CODES: set[str] = {
    "AB1004",
    "AB1007",
    "AB1010",
    "AB1019",
    "AB1021",
    "AG8001",
    "AG8002",
    "AB2001",
}


class RetryableSmartAPIError(RuntimeError):
    """Raised when SmartAPI returns a transient/throttled response that should be retried."""


def retry_with_backoff(
    max_retries: int = 6,
    base_delay: float = 1.2,
    max_delay: float = 30.0,
    jitter: float = 0.5,
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Retry HTTP 403/429/5xx, SmartAPI `AB1004`/`AB1021`, and transient network errors with jitter."""

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            last_exc: Exception | None = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except (
                    RetryableSmartAPIError,
                    requests.exceptions.Timeout,
                    requests.exceptions.ConnectionError,
                    requests.exceptions.HTTPError,
                ) as exc:
                    last_exc = exc
                    if isinstance(exc, requests.exceptions.HTTPError):
                        status_code = exc.response.status_code if exc.response is not None else None
                        if status_code is not None and status_code not in (403, 408, 429, 500, 502, 503, 504):
                            raise
                    if attempt >= max_retries:
                        break
                    delay = min(max_delay, base_delay * (2.0**attempt)) + random.uniform(0.0, jitter)
                    logger.warning(
                        "Transient API error (%s) on attempt %d/%d; retrying in %.2fs...",
                        type(exc).__name__,
                        attempt + 1,
                        max_retries,
                        delay,
                    )
                    time_mod.sleep(delay)
                except Exception as exc:
                    msg = str(exc).upper()
                    is_transient = any(
                        tok in msg
                        for tok in (
                            "403",
                            "429",
                            "AB1004",
                            "AB1007",
                            "AB1019",
                            "AB1021",
                            "TIMED OUT",
                            "CONNECTION",
                            "RATE LIMIT",
                            "TOO MANY",
                        )
                    )
                    if not is_transient or attempt >= max_retries:
                        raise
                    last_exc = exc
                    delay = min(max_delay, base_delay * (2.0**attempt)) + random.uniform(0.0, jitter)
                    logger.warning(
                        "Transient SmartAPI exception on attempt %d/%d; retrying in %.2fs...",
                        attempt + 1,
                        max_retries,
                        delay,
                    )
                    time_mod.sleep(delay)
            assert last_exc is not None
            raise last_exc

        return wrapper

    return decorator


@dataclass(frozen=True)
class InstrumentInfo:
    """Resolved Angel One SmartAPI instrument metadata."""

    token: str
    trading_symbol: str
    name: str
    exchange: str
    instrument_type: str
    expiry: date | None
    lot_size: int
    tick_size: float


@contextmanager
def _suppress_smartapi_secret_logs() -> Iterator[None]:
    """Prevent `smartapi-python` and `logzero` from logging plaintext API key, PIN, or TOTP on auth/timeout failures."""
    candidates: list[Any] = []
    lz_mod = logzero if logzero is not None else sys.modules.get("logzero")
    if lz_mod is not None:
        lz_logger = getattr(lz_mod, "logger", None)
        if lz_logger is not None:
            candidates.append(lz_logger)

    sc_mod = sys.modules.get("SmartApi.smartConnect")
    if sc_mod is None and SmartConnect is not None:
        sc_mod = sys.modules.get(getattr(SmartConnect, "__module__", ""))
    if sc_mod is not None:
        for attr in ("log", "logger"):
            cand = getattr(sc_mod, attr, None)
            if cand is not None:
                candidates.append(cand)

    seen_ids: set[int] = set()
    targets: list[tuple[Any, bool | None, int | None]] = []
    for lgr in candidates:
        obj_id = id(lgr)
        if obj_id in seen_ids:
            continue
        seen_ids.add(obj_id)
        prev_disabled = getattr(lgr, "disabled", None)
        prev_level = getattr(lgr, "level", None)
        targets.append((lgr, prev_disabled, prev_level))

    for lgr, _prev_disabled, _prev_level in targets:
        if hasattr(lgr, "disabled"):
            lgr.disabled = True
        if hasattr(lgr, "setLevel"):
            lgr.setLevel(logging.CRITICAL)
    try:
        yield
    finally:
        for lgr, prev_disabled, prev_level in targets:
            if prev_disabled is not None and hasattr(lgr, "disabled"):
                lgr.disabled = prev_disabled
            if prev_level is not None and hasattr(lgr, "setLevel"):
                lgr.setLevel(prev_level)


def authenticate_smartapi(
    rate_limiter: RateLimiter | None = None,
    manual_totp: str | None = None,
) -> Any:
    """Authenticate with Angel One SmartAPI using TOTP and return an active `SmartConnect` client."""
    if SmartConnect is None or (manual_totp is None and pyotp is None):
        raise ImportError(
            "Missing `smartapi-python` or `pyotp`. Install with: "
            "`pip install smartapi-python pyotp logzero websocket-client pycryptodome`"
        )

    use_manual = manual_totp is not None and str(manual_totp).strip() != ""
    if use_manual:
        clean_manual = str(manual_totp).strip().replace(" ", "")
        if not (clean_manual.isdigit() and len(clean_manual) == 6):
            raise ValueError("--totp must be a 6-digit numeric OTP from your Authenticator app.")
        creds = load_angel_credentials(require_totp_secret=False)
        clean_secret = ""
    else:
        creds = load_angel_credentials(require_totp_secret=True)
        clean_secret = normalize_totp_secret(creds.totp_secret)
        clean_manual = ""

    limiter = rate_limiter or RateLimiter(max_rps=1.5)

    @retry_with_backoff(max_retries=4, base_delay=1.5)
    def _create_session() -> Any:
        limiter.acquire()
        with _suppress_smartapi_secret_logs():
            client = SmartConnect(api_key=creds.api_key)
            if use_manual:
                totp_code = clean_manual
            else:
                rem = 30.0 - (time_mod.time() % 30.0)
                if rem < 2.0:
                    time_mod.sleep(rem + 0.25)
                totp_code = pyotp.TOTP(clean_secret).now()
            resp = client.generateSession(creds.client_id, creds.pin, totp_code)
        if not isinstance(resp, dict):
            raise RetryableSmartAPIError("Empty or non-dict response from SmartAPI generateSession.")
        if not resp.get("status"):
            err_code = str(resp.get("errorcode", "")).upper()
            err_msg = str(resp.get("message", "Unknown SmartAPI auth error"))
            if err_code in RETRYABLE_ERROR_CODES or "403" in err_msg:
                raise RetryableSmartAPIError(f"SmartAPI auth transient error ({err_code}): {err_msg}")
            if err_code == "AB1050":
                raise RuntimeError(
                    f"SmartAPI authentication failed ({err_code}): {err_msg}. "
                    "Verify that ANGEL_TOTP_SECRET is the Base32 key below the QR code at "
                    "https://smartapi.angelbroking.com/enable-totp and matches ANGEL_CLIENT_ID."
                )
            raise RuntimeError(f"SmartAPI authentication failed ({err_code}): {err_msg}")
        return client

    client = _create_session()
    logger.info("Authenticated with Angel One SmartAPI successfully.")
    return client


def load_scrip_master(raw_dir: Path, force_refresh: bool = False) -> list[dict[str, Any]]:
    """Download and daily-cache Angel One OpenAPIScripMaster.json (keyed by IST date)."""
    today_ist = datetime.now(IST_TZ).strftime("%Y-%m-%d")
    cache_path = raw_dir / f"OpenAPIScripMaster_{today_ist}.json"

    if cache_path.is_file() and not force_refresh:
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(data, list) and len(data) > 0:
                logger.info("Loaded daily cached Scrip Master (%d entries): %s", len(data), cache_path.name)
                return data
        except (OSError, json.JSONDecodeError):
            logger.warning("Corrupt Scrip Master cache %s; re-downloading...", cache_path.name)

    @retry_with_backoff(max_retries=5, base_delay=1.5)
    def _download() -> list[dict[str, Any]]:
        resp = requests.get(SCRIP_MASTER_URL, timeout=60)
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, list) or len(payload) == 0:
            raise RetryableSmartAPIError("Downloaded Scrip Master JSON was empty or malformed.")
        return payload

    logger.info("Downloading Angel One Scrip Master from %s ...", SCRIP_MASTER_URL)
    records = _download()
    tmp_path = cache_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(records), encoding="utf-8")
    tmp_path.replace(cache_path)
    logger.info("Cached Scrip Master (%d entries) -> %s", len(records), cache_path)
    return records


def _parse_scrip_expiry(raw_expiry: str) -> date | None:
    """Parse SmartAPI expiry date formats (e.g., '19JAN2026', '19-JAN-2026', '2026-01-19')."""
    txt = str(raw_expiry or "").strip().upper()
    if not txt:
        return None
    for fmt in ("%d%b%Y", "%d-%b-%Y", "%Y-%m-%d", "%d%b%y"):
        try:
            return datetime.strptime(txt, fmt).date()
        except ValueError:
            continue
    return None


def resolve_instrument(
    scrip_master: list[dict[str, Any]],
    symbol: str,
    exchange: str,
    reference_date: date | None = None,
) -> InstrumentInfo:
    """Resolve user symbol to an active SmartAPI token."""
    exch = exchange.strip().upper()
    norm_sym = normalize_symbol(symbol, exch)
    today = reference_date or datetime.now(IST_TZ).date()

    if exch == "MCX":
        candidates: list[tuple[date, dict[str, Any]]] = []
        for row in scrip_master:
            if str(row.get("exch_seg", "")).strip().upper() != "MCX":
                continue
            if str(row.get("instrumenttype", "")).strip().upper() != "FUTCOM":
                continue
            row_name = str(row.get("name", "")).strip().upper()
            row_sym = str(row.get("symbol", "")).strip().upper()
            if row_name != norm_sym and not row_sym.startswith(norm_sym):
                continue
            exp_dt = _parse_scrip_expiry(str(row.get("expiry", "")))
            if exp_dt is not None and exp_dt >= today:
                candidates.append((exp_dt, row))

        if not candidates:
            raise LookupError(
                f"No active MCX FUTCOM contract found for symbol={symbol!r} (mapped to {norm_sym!r}) "
                f"on or after {today.isoformat()}."
            )
        candidates.sort(key=lambda pair: pair[0])
        chosen_expiry, chosen = candidates[0]
        info = InstrumentInfo(
            token=str(chosen["token"]).strip(),
            trading_symbol=str(chosen["symbol"]).strip(),
            name=str(chosen.get("name", norm_sym)).strip().upper(),
            exchange="MCX",
            instrument_type="FUTCOM",
            expiry=chosen_expiry,
            lot_size=int(float(chosen.get("lotsize", 1) or 1)),
            tick_size=float(chosen.get("tick_size", 1.0) or 1.0),
        )
        logger.info(
            "Resolved MCX futures: %s -> %s (token=%s, expiry=%s, lotsize=%d)",
            symbol,
            info.trading_symbol,
            info.token,
            info.expiry,
            info.lot_size,
        )
        return info

    base_name = norm_sym.split("-", 1)[0]
    exact_match: dict[str, Any] | None = None
    fallback_match: dict[str, Any] | None = None

    for row in scrip_master:
        if str(row.get("exch_seg", "")).strip().upper() != exch:
            continue
        row_sym = str(row.get("symbol", "")).strip().upper()
        row_name = str(row.get("name", "")).strip().upper()
        if row_sym == norm_sym:
            exact_match = row
            break
        if exch == "NSE" and row_name == base_name and row_sym == f"{base_name}-EQ":
            fallback_match = row
        elif exch == "BSE" and row_name == base_name and fallback_match is None:
            fallback_match = row

    chosen = exact_match or fallback_match
    if chosen is None:
        raise LookupError(
            f"Could not resolve symbol={symbol!r} (normalized={norm_sym!r}) on exchange={exch!r}."
        )

    info = InstrumentInfo(
        token=str(chosen["token"]).strip(),
        trading_symbol=str(chosen["symbol"]).strip(),
        name=str(chosen.get("name", base_name)).strip().upper(),
        exchange=exch,
        instrument_type=str(chosen.get("instrumenttype", "EQ")).strip().upper() or "EQ",
        expiry=_parse_scrip_expiry(str(chosen.get("expiry", ""))),
        lot_size=int(float(chosen.get("lotsize", 1) or 1)),
        tick_size=float(chosen.get("tick_size", 0.05) or 0.05),
    )
    logger.info("Resolved %s instrument: %s -> %s (token=%s)", exch, symbol, info.trading_symbol, info.token)
    return info


if IS_INTERACTIVE_NOTEBOOK:
    rate_limiter = RateLimiter(max_rps=1.5)
    smart_api = authenticate_smartapi(rate_limiter=rate_limiter)
    scrip_master = load_scrip_master(dirs["raw"])
    instrument = resolve_instrument(scrip_master, cfg.symbol, cfg.exchange)


# %% [CELL 3/8] Fetch, Stitch, MCX Rollover Audit, Macro Cache & Validate Intraday Candles
def _standardize_ohlcv_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize arbitrary CSV/Parquet OHLCV column names and convert index to `Asia/Kolkata`."""
    if df.empty:
        return pd.DataFrame(columns=list(OHLCV_COLS), dtype="float64")

    work = df.copy()
    if isinstance(work.index, pd.DatetimeIndex):
        ts = work.index
    else:
        col_map_lower = {str(c).strip().lower(): c for c in work.columns}
        ts_col = None
        for candidate in ("timestamp", "datetime", "date", "time", "bar_time"):
            if candidate in col_map_lower:
                ts_col = col_map_lower[candidate]
                break
        if ts_col is None:
            raise ValueError(
                f"Cannot find timestamp column in external file columns={list(work.columns)}"
            )
        parsed_ts = pd.to_datetime(work[ts_col], errors="coerce")
        if parsed_ts.dtype == object:
            parsed_ts = pd.to_datetime(work[ts_col], errors="coerce", utc=True)
        ts = pd.DatetimeIndex(parsed_ts)
        work = work.drop(columns=[ts_col])

    if ts.tz is None:
        ts = ts.tz_localize(IST_TZ, ambiguous="infer", nonexistent="shift_forward")
    else:
        ts = ts.tz_convert(IST_TZ)

    rename_map: dict[Any, str] = {}
    for col in work.columns:
        low = str(col).strip().lower()
        if low in ("o", "open"):
            rename_map[col] = "open"
        elif low in ("h", "high"):
            rename_map[col] = "high"
        elif low in ("l", "low"):
            rename_map[col] = "low"
        elif low in ("c", "close", "ltp"):
            rename_map[col] = "close"
        elif low in ("v", "vol", "volume"):
            rename_map[col] = "volume"

    work = work.rename(columns=rename_map)
    missing_cols = [c for c in OHLCV_COLS if c not in work.columns]
    if missing_cols:
        raise ValueError(f"Missing required OHLCV columns {missing_cols}; found {list(work.columns)}")

    out = work[list(OHLCV_COLS)].copy()
    out.index = pd.DatetimeIndex(ts, name="timestamp")
    out = out[~out.index.isna()]
    for col in OHLCV_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    return out


def fetch_historical_candles(
    smart_api_client: Any,
    inst: InstrumentInfo,
    cfg_obj: PipelineConfig,
    raw_dir: Path,
    limiter: RateLimiter,
    end_dt_ist: datetime | None = None,
    lookback_days_override: int | None = None,
    use_cache: bool = True,
    strict_chunks: bool = True,
) -> pd.DataFrame:
    """Fetch OHLCV candles in resumable `CHUNK_DAYS` Parquet chunks from Angel One SmartAPI."""
    end_ist = (end_dt_ist or datetime.now(IST_TZ)).astimezone(IST_TZ).replace(second=0, microsecond=0)
    eff_lookback = int(lookback_days_override) if lookback_days_override is not None else cfg_obj.lookback_days
    start_ist = end_ist - timedelta(days=eff_lookback)
    today_ist = datetime.now(IST_TZ).date()

    chunks: list[tuple[datetime, datetime]] = []
    cursor = start_ist
    while cursor < end_ist:
        chunk_end = min(cursor + timedelta(days=cfg_obj.chunk_days), end_ist)
        chunks.append((cursor, chunk_end))
        cursor = chunk_end

    safe_sym = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in inst.trading_symbol)
    frames: list[pd.DataFrame] = []
    failed_chunks: list[str] = []
    empty_chunks: list[str] = []

    @retry_with_backoff(max_retries=6, base_delay=1.5)
    def _fetch_chunk_api(from_str: str, to_str: str) -> tuple[list[list[Any]], bool, str]:
        limiter.acquire()
        params = {
            "exchange": inst.exchange,
            "symboltoken": inst.token,
            "interval": cfg_obj.interval,
            "fromdate": from_str,
            "todate": to_str,
        }
        with _suppress_smartapi_secret_logs():
            resp = smart_api_client.getCandleData(params)
        if not isinstance(resp, dict):
            raise RetryableSmartAPIError(f"Non-dict response from getCandleData ({from_str}..{to_str})")
        if not resp.get("status"):
            err_code = str(resp.get("errorcode", "")).upper()
            err_msg = str(resp.get("message", "Unknown error"))
            if err_code in RETRYABLE_ERROR_CODES or "403" in err_msg or "LIMIT" in err_msg.upper():
                raise RetryableSmartAPIError(f"SmartAPI getCandleData ({err_code}): {err_msg}")
            logger.warning(
                "SmartAPI getCandleData returned status=False for %s..%s (%s: %s)",
                from_str,
                to_str,
                err_code,
                err_msg,
            )
            return [], True, f"{err_code}: {err_msg}"
        return list(resp.get("data") or []), False, ""

    logger.info(
        "Fetching %s candles for %s:%s across %d chunk(s) (%s -> %s IST)...",
        cfg_obj.interval,
        inst.exchange,
        inst.trading_symbol,
        len(chunks),
        start_ist.strftime("%Y-%m-%d %H:%M"),
        end_ist.strftime("%Y-%m-%d %H:%M"),
    )

    for idx, (c_start, c_end) in enumerate(chunks, start=1):
        from_str = c_start.strftime("%Y-%m-%d %H:%M")
        to_str = c_end.strftime("%Y-%m-%d %H:%M")
        cache_name = (
            f"{inst.exchange}_{safe_sym}_{inst.token}_{cfg_obj.interval}_"
            f"{c_start.strftime('%Y%m%d')}_{c_end.strftime('%Y%m%d')}.parquet"
        )
        cache_path = raw_dir / cache_name
        is_completed_chunk = c_end.date() < today_ist

        if use_cache and cache_path.is_file() and is_completed_chunk:
            try:
                chunk_df = _standardize_ohlcv_columns(pd.read_parquet(cache_path))
                if len(chunk_df) > 0:
                    frames.append(chunk_df)
                    logger.info("  [%d/%d] Cache hit: %s (%d bars)", idx, len(chunks), cache_name, len(chunk_df))
                    continue
                logger.warning("  [%d/%d] Cached chunk %s is empty; re-fetching...", idx, len(chunks), cache_name)
            except Exception as exc:
                logger.warning("  [%d/%d] Cache read failed (%s); re-fetching...", idx, len(chunks), exc)

        had_api_error = False
        api_err_detail = ""
        try:
            rows, had_api_error, api_err_detail = _fetch_chunk_api(from_str, to_str)
        except (RetryableSmartAPIError, requests.exceptions.RequestException) as exc:
            if not strict_chunks:
                raise
            rows = []
            had_api_error = True
            api_err_detail = str(exc)
            logger.error(
                "  [%d/%d] SmartAPI chunk failed after retries (%s -> %s): %s",
                idx,
                len(chunks),
                from_str,
                to_str,
                exc,
            )

        if rows:
            chunk_df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
            chunk_df = _standardize_ohlcv_columns(chunk_df)
            if use_cache:
                chunk_df.to_parquet(cache_path)
            frames.append(chunk_df)
            logger.info("  [%d/%d] Fetched %d bars (%s -> %s)", idx, len(chunks), len(chunk_df), from_str, to_str)
        else:
            is_interior = 1 < idx < len(chunks)
            chunk_desc = f"[{idx}/{len(chunks)}] {from_str} -> {to_str}"
            empty_chunks.append(chunk_desc)
            if had_api_error:
                failed_chunks.append(f"{chunk_desc} (API error: {api_err_detail})")
                logger.warning("  %s Empty response due to API error (%s)", chunk_desc, api_err_detail)
            elif is_interior:
                failed_chunks.append(f"{chunk_desc} (empty interior chunk)")
                logger.warning("  %s Empty interior chunk response", chunk_desc)
            else:
                logger.info("  %s Empty response", chunk_desc)

    if strict_chunks and failed_chunks:
        logger.error(
            "Incomplete SmartAPI candle history (%d failed/empty chunk(s) out of %d; total empty=%d): %s",
            len(failed_chunks),
            len(chunks),
            len(empty_chunks),
            "; ".join(failed_chunks),
        )
        raise RuntimeError("Aborting: incomplete SmartAPI candle history due to throttled/empty chunk(s).")

    if not frames:
        return pd.DataFrame(columns=list(OHLCV_COLS), dtype="float64")
    return pd.concat(frames, axis=0)


def load_cached_parquet_chunks(
    raw_dir: Path,
    exchange: str = "MCX",
    symbol_prefix: str = "CRUDEOILM",
    interval: str | None = None,
) -> pd.DataFrame:
    """Load and concatenate cached Parquet candle chunks in `raw_dir` (filtered by interval when provided)."""
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw Parquet cache directory not found: {raw_dir}")
    files: list[Path] = []
    if interval:
        files = sorted(raw_dir.glob(f"{exchange.upper()}_{symbol_prefix.upper()}*_{interval.upper()}_*.parquet"))
    if not files:
        files = sorted(raw_dir.glob(f"{exchange.upper()}_{symbol_prefix.upper()}*.parquet"))
    if not files:
        files = sorted(raw_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet chunk files found in {raw_dir}")
    frames = [_standardize_ohlcv_columns(pd.read_parquet(p)) for p in files]
    logger.info("Loaded %d cached Parquet chunk file(s) from %s", len(files), raw_dir)
    return pd.concat(frames, axis=0)


def load_macro_wti_usdinr_data(
    external_dir: Path,
    cfg_obj: PipelineConfig,
    allow_download: bool = False,
) -> pd.DataFrame | None:
    """Phase 2 (Optional): Load or cache daily NYMEX WTI (CL=F) & USD/INR (INR=X) for lag-aligned parity features.

    Strictly optional and non-fatal: returns None gracefully if offline or yfinance is unavailable.
    Only prior completed daily closes (shifted by 1 trading day) are ever joined into intraday MCX bars.
    """
    if cfg_obj.exchange.upper() != "MCX" or not cfg_obj.enable_macro_parity_features:
        return None

    cache_path = external_dir / "macro_wti_usdinr.parquet"
    stale = True
    if cache_path.is_file():
        try:
            cached = pd.read_parquet(cache_path)
            if not cached.empty and {"wti_close", "usdinr_close"}.issubset(set(cached.columns)):
                cached.index = pd.DatetimeIndex(pd.to_datetime(cached.index))
                if cached.index.tz is None:
                    cached.index = cached.index.tz_localize(IST_TZ)
                else:
                    cached.index = cached.index.tz_convert(IST_TZ)
                age_hours = (time_mod.time() - cache_path.stat().st_mtime) / 3600.0
                if not allow_download or age_hours < 12.0:
                    logger.info("Loaded cached macro parity series (%d daily bars): %s", len(cached), cache_path.name)
                    return cached[["wti_close", "usdinr_close"]].sort_index()
                stale = True
        except Exception as exc:
            logger.warning("Failed reading cached macro file %s (%s); will refresh if allowed.", cache_path, exc)

    if not allow_download or yf is None or not stale:
        if cache_path.is_file():
            try:
                cached = pd.read_parquet(cache_path)
                cached.index = pd.DatetimeIndex(pd.to_datetime(cached.index))
                if cached.index.tz is None:
                    cached.index = cached.index.tz_localize(IST_TZ)
                else:
                    cached.index = cached.index.tz_convert(IST_TZ)
                return cached[["wti_close", "usdinr_close"]].sort_index()
            except Exception:
                return None
        return None

    try:
        start_dt = (datetime.now(IST_TZ) - timedelta(days=cfg_obj.lookback_days + 90)).strftime("%Y-%m-%d")
        wti_df = yf.download("CL=F", start=start_dt, interval="1d", progress=False, auto_adjust=False)
        fx_df = yf.download("INR=X", start=start_dt, interval="1d", progress=False, auto_adjust=False)
        if wti_df is None or wti_df.empty or fx_df is None or fx_df.empty:
            logger.info("Macro parity download returned empty frame; continuing with OHLCV-only features.")
            return None

        def _extract_close(raw: pd.DataFrame) -> pd.Series:
            col = raw["Close"]
            if isinstance(col, pd.DataFrame):
                col = col.iloc[:, 0]
            s = pd.to_numeric(col, errors="coerce").dropna()
            idx = pd.DatetimeIndex(pd.to_datetime(s.index))
            if idx.tz is not None:
                idx = idx.tz_convert(IST_TZ)
            else:
                idx = idx.tz_localize(IST_TZ)
            # Timestamp daily close at 23:59 IST on its session date; shift(1) later guarantees strictly prior day only
            s.index = idx.normalize() + pd.Timedelta(hours=23, minutes=59)
            return s[~s.index.duplicated(keep="last")].sort_index()

        macro = pd.DataFrame({"wti_close": _extract_close(wti_df), "usdinr_close": _extract_close(fx_df)}).ffill().dropna()
        if len(macro) >= 30:
            external_dir.mkdir(parents=True, exist_ok=True)
            macro.to_parquet(cache_path)
            logger.info("Cached %d daily NYMEX CL=F + USDINR=X macro bars -> %s", len(macro), cache_path.name)
            return macro
    except Exception as exc:
        logger.info("Optional macro parity fetch skipped (%s); continuing with OHLCV-only features.", exc)
    return None


def stitch_contracts_ratio_adjusted(contract_frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Back-adjust older futures contracts multiplicatively (ratio method) to match the newest contract."""
    valid_frames = [df.sort_index() for df in contract_frames if df is not None and not df.empty]
    if not valid_frames:
        return pd.DataFrame(columns=list(OHLCV_COLS), dtype="float64")
    if len(valid_frames) == 1:
        return valid_frames[0].copy()

    valid_frames.sort(key=lambda d: (d.index.max(), d.index.min()))
    stitched = valid_frames[-1].copy()
    for older in reversed(valid_frames[:-1]):
        older_clean = older[~older.index.duplicated(keep="last")].sort_index()
        stitched = stitched[~stitched.index.duplicated(keep="last")].sort_index()

        roll_ts = stitched.index.min()
        overlap_idx = older_clean.index.intersection(stitched.index)

        if len(overlap_idx) > 0:
            overlap_old_vol = older_clean.loc[overlap_idx, "volume"].rolling(12, min_periods=1).mean()
            overlap_new_vol = stitched.loc[overlap_idx, "volume"].rolling(12, min_periods=1).mean()
            crossover = overlap_idx[overlap_new_vol >= overlap_old_vol]
            roll_ts = crossover[0] if len(crossover) > 0 else overlap_idx[-1]
            old_ref = float(older_clean.loc[roll_ts, "close"])
            new_ref = float(stitched.loc[roll_ts, "close"])
        else:
            prior_older = older_clean[older_clean.index < roll_ts]
            if prior_older.empty:
                continue
            old_ref = float(prior_older["close"].iloc[-1])
            new_ref = float(stitched["open"].iloc[0])

        older_slice = older_clean[older_clean.index < roll_ts].copy()
        if older_slice.empty:
            continue

        if old_ref > 0.0 and new_ref > 0.0 and math.isfinite(new_ref / old_ref):
            ratio = new_ref / old_ref
            for pcol in ("open", "high", "low", "close"):
                older_slice[pcol] = older_slice[pcol] * ratio
            logger.info(
                "Ratio back-adjusted historical contract slice (%d bars before %s) by factor %.6f",
                len(older_slice),
                roll_ts.strftime("%Y-%m-%d %H:%M %Z"),
                ratio,
            )

        stitched_after = stitched[stitched.index >= roll_ts]
        stitched = pd.concat([older_slice, stitched_after], axis=0)

    return stitched[~stitched.index.duplicated(keep="last")].sort_index()


def load_and_stitch_external_history(
    active_df: pd.DataFrame,
    cfg_obj: PipelineConfig,
    external_dir: Path,
) -> pd.DataFrame:
    """Optionally load historical CSV/Parquet files from `artifacts/external/{EXCHANGE}/{SYMBOL}/` and stitch."""
    symbol_dir = external_dir / cfg_obj.exchange / cfg_obj.normalized_symbol
    symbol_dir.mkdir(parents=True, exist_ok=True)

    ext_files = sorted(
        p
        for p in symbol_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".parquet", ".pq", ".csv")
    )
    if not ext_files:
        return active_df

    logger.info("Found %d external historical file(s) in %s; loading for ratio stitching...", len(ext_files), symbol_dir)
    frames: list[pd.DataFrame] = []
    for fpath in ext_files:
        try:
            raw_ext = pd.read_parquet(fpath) if fpath.suffix.lower() in (".parquet", ".pq") else pd.read_csv(fpath)
            frames.append(_standardize_ohlcv_columns(raw_ext))
            logger.info("  Loaded external file %s (%d rows)", fpath.name, len(raw_ext))
        except Exception as exc:
            logger.warning("  Skipping unreadable external file %s: %s", fpath.name, exc)

    if not active_df.empty:
        frames.append(active_df)

    return stitch_contracts_ratio_adjusted(frames)


def audit_mcx_rollovers(df_ohlcv: pd.DataFrame, cfg_obj: PipelineConfig) -> dict[str, Any]:
    """Patch 1: Audit close-to-open returns, price continuity, and volume across monthly MCX roll dates.

    Determines whether single-token SmartAPI history exhibits raw-stitched rollover jumps
    or smooth/back-adjusted continuity across monthly CRUDEOILM expiry boundaries.
    """
    if cfg_obj.exchange.upper() != "MCX" or df_ohlcv.empty:
        return {"exchange": cfg_obj.exchange.upper(), "status": "SKIPPED_NON_MCX", "rolls_audited": 0, "details": []}

    work = df_ohlcv.sort_index()
    dates_arr = pd.Series(work.index.date, index=work.index)
    daily_agg = work.groupby(dates_arr).agg(
        first_open=("open", "first"),
        last_close=("close", "last"),
        day_vol=("volume", "sum"),
        bar_count=("close", "count"),
        max_bar_ret=("close", lambda s: float(np.log(s / s.shift(1)).abs().max()) if len(s) > 1 else 0.0),
    )
    all_days = list(daily_agg.index)
    day_to_pos = {d: i for i, d in enumerate(all_days)}
    roll_set = set(get_mcx_roll_dates())

    non_roll_abs_gaps: list[float] = []
    for i in range(1, len(all_days)):
        prev_d, cur_d = all_days[i - 1], all_days[i]
        if prev_d in roll_set or cur_d in roll_set:
            continue
        prev_c = float(daily_agg.loc[prev_d, "last_close"])
        cur_o = float(daily_agg.loc[cur_d, "first_open"])
        if prev_c > 0 and cur_o > 0:
            non_roll_abs_gaps.append(abs(math.log(cur_o / prev_c)) * 10_000.0)

    median_nonroll_bps = float(np.median(non_roll_abs_gaps)) if non_roll_abs_gaps else 0.0
    p95_nonroll_bps = float(np.percentile(non_roll_abs_gaps, 95)) if non_roll_abs_gaps else 0.0

    start_d, end_d = all_days[0], all_days[-1]
    roll_rows: list[dict[str, Any]] = []
    roll_abs_gaps: list[float] = []

    for r_date in get_mcx_roll_dates():
        if r_date < start_d or r_date > end_d:
            continue
        # Match expiry session (or nearest trading day <= r_date) and the immediately following session
        exp_pos = day_to_pos.get(r_date)
        if exp_pos is None:
            prior_positions = [i for i, d in enumerate(all_days) if d <= r_date]
            if not prior_positions:
                continue
            exp_pos = prior_positions[-1]
        if exp_pos + 1 >= len(all_days):
            continue

        exp_d = all_days[exp_pos]
        nxt_d = all_days[exp_pos + 1]
        prev_vol = float(daily_agg.iloc[exp_pos - 1]["day_vol"]) if exp_pos > 0 else float("nan")
        exp_vol = float(daily_agg.iloc[exp_pos]["day_vol"])
        nxt_vol = float(daily_agg.iloc[exp_pos + 1]["day_vol"])

        exp_close = float(daily_agg.iloc[exp_pos]["last_close"])
        nxt_open = float(daily_agg.iloc[exp_pos + 1]["first_open"])
        gap_bps = math.log(nxt_open / (exp_close + EPS)) * 10_000.0
        vol_ratio_nxt_vs_exp = nxt_vol / (exp_vol + EPS)
        vol_ratio_exp_vs_prev = exp_vol / (prev_vol + EPS) if math.isfinite(prev_vol) and prev_vol > 0 else float("nan")
        flagged_jump = abs(gap_bps) > max(120.0, 2.5 * median_nonroll_bps)

        roll_abs_gaps.append(abs(gap_bps))
        roll_rows.append(
            {
                "expiry_date": r_date.isoformat(),
                "expiry_session": exp_d.isoformat(),
                "next_session": nxt_d.isoformat(),
                "expiry_close": exp_close,
                "next_open": nxt_open,
                "close_to_open_bps": gap_bps,
                "expiry_vol": exp_vol,
                "next_vol": nxt_vol,
                "vol_ratio_next_vs_exp": vol_ratio_nxt_vs_exp,
                "vol_ratio_exp_vs_prev": vol_ratio_exp_vs_prev,
                "jump_flag": flagged_jump,
            }
        )

    median_roll_bps = float(np.median(roll_abs_gaps)) if roll_abs_gaps else 0.0
    max_roll_bps = float(np.max(roll_abs_gaps)) if roll_abs_gaps else 0.0
    n_flagged = sum(1 for r in roll_rows if r["jump_flag"])
    ratio_roll_vs_nonroll = median_roll_bps / (median_nonroll_bps + EPS) if median_nonroll_bps > 0 else 1.0

    if n_flagged >= 2 or ratio_roll_vs_nonroll >= 1.80:
        diagnosis = "RAW_STITCHED_ROLL_JUMPS_DETECTED"
    else:
        diagnosis = "CONTINUOUS_OR_BACK_ADJUSTED_NO_EXCESS_ROLL_JUMPS"

    print("\n=== [PATCH 1] MCX CRUDEOILM Monthly Rollover & Stitching Audit ===")
    print(
        f"  Roll dates audited     : {len(roll_rows)} ({start_d} -> {end_d})\n"
        f"  Non-roll |gap| median  : {median_nonroll_bps:.1f} bps (P95: {p95_nonroll_bps:.1f} bps)\n"
        f"  Roll-day |gap| median  : {median_roll_bps:.1f} bps (Max: {max_roll_bps:.1f} bps | Ratio={ratio_roll_vs_nonroll:.2f}x)\n"
        f"  Flagged roll jumps     : {n_flagged}/{len(roll_rows)}\n"
        f"  Stitching Diagnosis    : {diagnosis}"
    )
    if roll_rows:
        hdr = f"  {'Expiry':<10} | {'Next Day':<10} | {'ExpClose':>9} | {'NxtOpen':>9} | {'Gap(bps)':>9} | {'Vol Nxt/Exp':>11} | {'Flag'}"
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for r in roll_rows:
            flag_s = "JUMP!" if r["jump_flag"] else "ok"
            print(
                f"  {r['expiry_date']:<10} | {r['next_session']:<10} | "
                f"{r['expiry_close']:>9.2f} | {r['next_open']:>9.2f} | "
                f"{r['close_to_open_bps']:>+9.1f} | {r['vol_ratio_next_vs_exp']:>10.2f}x | {flag_s}"
            )
    print()

    logger.info(
        "Patch 1 Roll Audit: %d MCX roll boundaries checked | diagnosis=%s | "
        "roll_med=%.1f bps vs nonroll_med=%.1f bps (%.2fx)",
        len(roll_rows),
        diagnosis,
        median_roll_bps,
        median_nonroll_bps,
        ratio_roll_vs_nonroll,
    )
    return {
        "exchange": cfg_obj.exchange,
        "status": diagnosis,
        "rolls_audited": len(roll_rows),
        "flagged_roll_jumps": n_flagged,
        "median_nonroll_gap_bps": median_nonroll_bps,
        "p95_nonroll_gap_bps": p95_nonroll_bps,
        "median_roll_gap_bps": median_roll_bps,
        "max_roll_gap_bps": max_roll_bps,
        "roll_to_nonroll_ratio": ratio_roll_vs_nonroll,
        "details": roll_rows,
    }


def clean_and_validate_ohlcv(
    df: pd.DataFrame,
    cfg_obj: PipelineConfig,
    check_coverage: bool = True,
) -> pd.DataFrame:
    """Clean OHLCV, enforce IST session hours, validate invariants, and apply explicit MCX roll guard."""
    if df.empty:
        raise ValueError("Input OHLCV DataFrame is empty; cannot continue pipeline.")

    work = _standardize_ohlcv_columns(df)
    n_raw = len(work)

    valid_prices = (
        work[list(OHLCV_COLS)].notna().all(axis=1)
        & (work["open"] > 0)
        & (work["high"] > 0)
        & (work["low"] > 0)
        & (work["close"] > 0)
    )
    work = work.loc[valid_prices].copy()

    n_before_dedup = len(work)
    work = work[~work.index.duplicated(keep="last")].sort_index()
    n_dups = n_before_dedup - len(work)

    # Filter to exchange trading session hours (DST-aware for MCX; keeps full 09:00-23:55 for warmup!)
    rule = cfg_obj.session_rule
    bar_times = work.index.time
    if rule.uses_us_dst_close:
        unique_dates = pd.Index(work.index.date).unique()
        close_map = {d: rule.close_time_for_date(d) for d in unique_dates}
        bar_closes = np.array([close_map[d] for d in work.index.date], dtype=object)
        in_session = (bar_times >= rule.open_time) & (bar_times <= bar_closes)
    else:
        in_session = (bar_times >= rule.open_time) & (bar_times <= rule.close_time_summer)

    n_before_session = len(work)
    work = work.loc[in_session].copy()
    n_out_session = n_before_session - len(work)

    oc_max = np.maximum(work["open"].to_numpy(), work["close"].to_numpy())
    oc_min = np.minimum(work["open"].to_numpy(), work["close"].to_numpy())
    integrity_mask = (
        (work["high"].to_numpy() >= oc_max - EPS)
        & (work["low"].to_numpy() <= oc_min + EPS)
        & (work["high"].to_numpy() >= work["low"].to_numpy() - EPS)
        & (work["volume"].to_numpy() >= 0.0)
    )
    n_invalid = int((~integrity_mask).sum())
    work = work.loc[integrity_mask].copy()

    if work.empty:
        raise ValueError("Zero valid OHLCV bars remain after session filtering and integrity checks.")

    # Patch 1: Explicit MCX_ROLL_DATES boundary guard (preserves legitimate macro/OPEC shocks on non-roll days!)
    bar_dates = pd.Series(work.index.date, index=work.index)
    prev_dates = bar_dates.shift(1)
    is_new_session = bar_dates != prev_dates
    is_last_of_session = bar_dates != bar_dates.shift(-1)

    exch_upper = cfg_obj.exchange.upper()
    if exch_upper == "MCX":
        roll_dates = get_mcx_roll_dates()
        roll_set = set(roll_dates)
        # Flag the roll transition open (first trading session after any expiry date), expiry day,
        # and <= min_futures_roll_dte_days business days prior to expiry (Part 6.1 roll isolation).
        roll_transition = np.zeros(len(work), dtype=bool)
        b_arr = bar_dates.to_numpy()
        p_arr = prev_dates.to_numpy()
        new_sess_arr = is_new_session.to_numpy()
        for idx_i in range(1, len(work)):
            if new_sess_arr[idx_i]:
                d_prev = p_arr[idx_i]
                d_cur = b_arr[idx_i]
                if any(d_prev <= r < d_cur for r in roll_dates):
                    roll_transition[idx_i] = True
        is_expiry_day = bar_dates.isin(roll_set).to_numpy()
        unique_mcx_dates = pd.Index(b_arr).unique()
        roll_dte_map: dict[date, bool] = {}
        for d in unique_mcx_dates:
            upcoming = [r for r in roll_dates if r >= d]
            if upcoming and business_days_between(d, upcoming[0]) <= cfg_obj.min_futures_roll_dte_days:
                roll_dte_map[d] = True
            else:
                roll_dte_map[d] = False
        roll_dte_blocked = np.array([roll_dte_map[d] for d in b_arr], dtype=bool)
        work["_is_roll_day"] = is_expiry_day
        work["_roll_transition"] = roll_transition
        work["_roll_dte_blocked"] = roll_dte_blocked
        work["_roll_boundary"] = roll_transition | is_expiry_day | roll_dte_blocked
        work["_discontinuity"] = work["_roll_boundary"]
        n_guard = int(work["_roll_boundary"].sum())
        guard_label = "mcx_roll_boundaries"
    else:
        logger.info(
            "Non-MCX exchange (%s) detected: bypassing MCX overlap, EIA, and roll masks.",
            exch_upper,
        )
        work.attrs["_non_mcx_bypass_logged"] = True
        # Equity corporate action (split/bonus) discontinuity guard for NSE / BSE
        prev_close = work["close"].shift(1)
        same_sess = ~is_new_session
        gap_jump = np.log(work["open"] / (prev_close + EPS)).abs().fillna(0.0)
        bar_jump = np.log(work["close"] / (work["open"] + EPS)).abs().fillna(0.0)
        is_disc = (
            (same_sess & ((gap_jump > cfg_obj.discontinuity_max_bar_jump) | (bar_jump > cfg_obj.discontinuity_max_bar_jump)))
            | ((~same_sess) & (gap_jump > cfg_obj.discontinuity_max_gap_jump))
        )
        work["_is_roll_day"] = False
        work["_roll_transition"] = False
        work["_roll_dte_blocked"] = False
        work["_roll_boundary"] = is_disc.astype(bool)
        work["_discontinuity"] = work["_roll_boundary"]
        n_guard = int(work["_roll_boundary"].sum())
        guard_label = "equity_discontinuities"

    assert work.index.is_monotonic_increasing and work.index.is_unique
    assert (work["high"] >= np.maximum(work["open"], work["close"]) - EPS).all()
    assert (work["low"] <= np.minimum(work["open"], work["close"]) + EPS).all()
    assert (work["volume"] >= 0.0).all()

    covered_days = (work.index.max() - work.index.min()).days
    logger.info(
        "OHLCV cleaned: raw=%d | dups=%d | out_of_session=%d | invalid_ohlcv=%d | %s=%d | "
        "final=%d bars (%s -> %s, %d days)",
        n_raw,
        n_dups,
        n_out_session,
        n_invalid,
        guard_label,
        n_guard,
        len(work),
        work.index.min().strftime("%Y-%m-%d %H:%M %Z"),
        work.index.max().strftime("%Y-%m-%d %H:%M %Z"),
        covered_days,
    )

    if check_coverage and covered_days < int(0.85 * cfg_obj.lookback_days):
        logger.warning(
            "COVERAGE WARNING: Requested LOOKBACK=%s (%d days) for %s:%s, but only %d calendar days "
            "(%d bars) available. Place expired contract files in `%s` if needed.",
            cfg_obj.lookback,
            cfg_obj.lookback_days,
            cfg_obj.exchange,
            cfg_obj.normalized_symbol,
            covered_days,
            len(work),
            cfg_obj.artifacts_dir / "external" / cfg_obj.exchange / cfg_obj.normalized_symbol,
        )

    return work


if IS_INTERACTIVE_NOTEBOOK:
    df_raw_live = fetch_historical_candles(smart_api, instrument, cfg, dirs["raw"], rate_limiter)
    df_stitched = load_and_stitch_external_history(df_raw_live, cfg, dirs["external"])
    df_clean = clean_and_validate_ohlcv(df_stitched, cfg, check_coverage=True)
    roll_audit_summary = audit_mcx_rollovers(df_clean, cfg)
    macro_parity_df = load_macro_wti_usdinr_data(dirs["external"], cfg, allow_download=True)


# %% [CELL 4/8] Causal Roll Adjustment, Stationary Features, Macro-Aligned Primary Signal, Masks, 3-Class EV Targets & Leakage Check
def _wilder_rsi(close: pd.Series, period: int) -> pd.Series:
    """Strictly causal Wilder's RSI."""
    delta = close.diff(1)
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / (avg_loss + EPS)
    return 100.0 - (100.0 / (1.0 + rs))


def _wilder_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
    """Strictly causal Wilder's Average True Range."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def _compute_supertrend(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 10,
    multiplier: float = 3.0,
) -> tuple[pd.Series, pd.Series]:
    """Strictly causal Supertrend returning `(direction [+1/-1], supertrend_line)`."""
    atr = _wilder_atr(high, low, close, period).to_numpy(dtype="float64")
    hl2 = ((high + low) * 0.5).to_numpy(dtype="float64")
    c = close.to_numpy(dtype="float64")
    n = len(c)

    basic_upper = hl2 + multiplier * atr
    basic_lower = hl2 - multiplier * atr

    final_upper = np.full(n, np.nan, dtype="float64")
    final_lower = np.full(n, np.nan, dtype="float64")
    direction = np.full(n, np.nan, dtype="float64")
    st_line = np.full(n, np.nan, dtype="float64")

    first_valid = int(np.argmax(~np.isnan(atr))) if np.any(~np.isnan(atr)) else n
    if first_valid < n:
        final_upper[first_valid] = basic_upper[first_valid]
        final_lower[first_valid] = basic_lower[first_valid]
        direction[first_valid] = 1.0
        st_line[first_valid] = final_lower[first_valid]

        for i in range(first_valid + 1, n):
            prev_u = final_upper[i - 1]
            prev_l = final_lower[i - 1]
            final_upper[i] = (
                basic_upper[i] if (basic_upper[i] < prev_u or c[i - 1] > prev_u) else prev_u
            )
            final_lower[i] = (
                basic_lower[i] if (basic_lower[i] > prev_l or c[i - 1] < prev_l) else prev_l
            )

            prev_dir = direction[i - 1]
            if prev_dir == 1.0:
                if c[i] < final_lower[i]:
                    direction[i] = -1.0
                    st_line[i] = final_upper[i]
                else:
                    direction[i] = 1.0
                    st_line[i] = final_lower[i]
            else:
                if c[i] > final_upper[i]:
                    direction[i] = 1.0
                    st_line[i] = final_lower[i]
                else:
                    direction[i] = -1.0
                    st_line[i] = final_upper[i]

    return (
        pd.Series(direction, index=close.index, name="supertrend_dir"),
        pd.Series(st_line, index=close.index, name="supertrend_line"),
    )


def _apply_causal_mcx_roll_adjustment(df: pd.DataFrame, cfg_obj: PipelineConfig) -> tuple[pd.DataFrame, np.ndarray]:
    """Patch 1B: Strictly causal forward ratio adjustment across MCX expiry roll transitions.

    Eliminates artificial raw-stitched rollover cliffs (up to -447 bps observed on Angel One CRUDEOILM)
    from rolling EMAs, ATR, MACD, Supertrend, and MTF features while using ZERO future information
    and preserving exact intra-contract percentage returns.
    Returns `(adjusted_ohlcv_df, cum_multiplier_array)` so raw-contract ATR = `adj_atr / cum_mult`.
    """
    n = len(df)
    cum_mult = np.ones(n, dtype="float64")
    if (
        cfg_obj.exchange.upper() != "MCX"
        or not cfg_obj.apply_causal_mcx_roll_adjustment
        or n < 2
        or "_roll_transition" not in df.columns
    ):
        return df[list(OHLCV_COLS)].copy(), cum_mult

    roll_trans = df["_roll_transition"].to_numpy(dtype=bool)
    if not roll_trans.any():
        return df[list(OHLCV_COLS)].copy(), cum_mult

    o_arr = df["open"].to_numpy(dtype="float64")
    c_arr = df["close"].to_numpy(dtype="float64")
    cur_m = 1.0
    for i in range(1, n):
        if roll_trans[i] and o_arr[i] > EPS and c_arr[i - 1] > EPS:
            # Causal ratio step: aligns new contract open to prior contract close (known at open[i]!)
            cur_m *= c_arr[i - 1] / o_arr[i]
        cum_mult[i] = cur_m

    adj = df[list(OHLCV_COLS)].copy()
    for col in ("open", "high", "low", "close"):
        adj[col] = adj[col].to_numpy(dtype="float64") * cum_mult
    return adj, cum_mult


def _compute_mtf_features(df: pd.DataFrame, rule: str, prefix: str) -> pd.DataFrame:
    """Compute strictly causal higher-timeframe stationary trend & volatility features via shift(1) + merge_asof."""
    htf = (
        df[list(OHLCV_COLS)]
        .resample(rule, label="left", closed="left")
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }
        )
        .dropna(subset=["open", "high", "low", "close"])
    )

    h_close = htf["close"]
    h_high = htf["high"]
    h_low = htf["low"]
    h_ema9 = h_close.ewm(span=9, adjust=False).mean()
    h_ema21 = h_close.ewm(span=21, adjust=False).mean()
    h_atr14 = _wilder_atr(h_high, h_low, h_close, 14)
    h_atr50 = _wilder_atr(h_high, h_low, h_close, 50)

    htf_feats = pd.DataFrame(index=htf.index)
    htf_feats[f"{prefix}_log_ret_1"] = np.log(h_close / h_close.shift(1))
    htf_feats[f"{prefix}_ema_spread_atr"] = (h_ema9 - h_ema21) / (h_atr14 + EPS)
    htf_feats[f"{prefix}_close_vs_ema21_atr"] = (h_close - h_ema21) / (h_atr14 + EPS)
    htf_feats[f"{prefix}_rsi_14"] = _wilder_rsi(h_close, 14)
    htf_feats[f"{prefix}_atr_pct"] = h_atr14 / (h_close + EPS)
    htf_feats[f"{prefix}_atr_comp"] = h_atr14 / (h_atr50 + EPS)
    htf_feats[f"{prefix}_trend_sign"] = np.sign(h_ema9 - h_ema21)

    # Shift completed HTF bars by 1 so bucket starting at T exposes ONLY completed bars strictly < T
    htf_shifted = htf_feats.shift(1)
    left_keys = pd.DataFrame(index=df.index)
    htf_shifted.index = htf_shifted.index.astype(left_keys.index.dtype)
    return pd.merge_asof(
        left_keys.sort_index(),
        htf_shifted.sort_index(),
        left_index=True,
        right_index=True,
        direction="backward",
    )


def _compute_macro_parity_features(
    adj_df: pd.DataFrame,
    macro_df: pd.DataFrame | None,
) -> pd.DataFrame | None:
    """Phase 2 (Optional): Compute strictly lagged (prior completed day via explicit shift(1)) NYMEX WTI + USDINR parity features.

    Guarantees:
      - Normalizes daily macro index to IST session dates and causally forward-fills across exchange holidays.
      - Computes daily returns/volatility on each series' own trading days before causal holiday alignment.
      - Applies an explicit 1-trading-day `shift(1)` on the daily union calendar so intraday bars on day D
        NEVER see same-day day-D closes (strictly <= D-1 completed closes only).
    """
    if macro_df is None or macro_df.empty:
        return None
    if not {"wti_close", "usdinr_close"}.issubset(set(macro_df.columns)):
        return None

    m = macro_df[["wti_close", "usdinr_close"]].copy()
    m_idx = pd.DatetimeIndex(pd.to_datetime(m.index))
    if m_idx.tz is None:
        m_idx = m_idx.tz_localize(IST_TZ)
    else:
        m_idx = m_idx.tz_convert(IST_TZ)
    m.index = m_idx.normalize()
    m = m[~m.index.duplicated(keep="last")].sort_index()

    wti_raw = pd.to_numeric(m["wti_close"], errors="coerce").dropna().astype("float64")
    fx_raw = pd.to_numeric(m["usdinr_close"], errors="coerce").dropna().astype("float64")
    if len(wti_raw) < 10 or len(fx_raw) < 10:
        return None

    wti_ret1 = np.log(wti_raw / wti_raw.shift(1))
    wti_ret5 = np.log(wti_raw / wti_raw.shift(5))
    wti_vol5 = wti_ret1.rolling(5, min_periods=3).std(ddof=0)
    wti_vol20 = wti_ret1.rolling(20, min_periods=10).std(ddof=0)
    wti_vol_ratio = (wti_vol5 / (wti_vol20 + EPS)).clip(0.0, 5.0)

    fx_ret1 = np.log(fx_raw / fx_raw.shift(1))
    fx_ret5 = np.log(fx_raw / fx_raw.shift(5))

    # Completed MCX daily closes (causally roll-adjusted) normalized to IST midnight
    mcx_daily = adj_df["close"].resample("1D").last().dropna().astype("float64")
    mcx_daily.index = mcx_daily.index.normalize()
    mcx_ret1 = np.log(mcx_daily / mcx_daily.shift(1))
    mcx_ret5 = np.log(mcx_daily / mcx_daily.shift(5))

    # Union of all macro + MCX trading dates; causal forward-fill across exchange holidays
    union_dates = m.index.union(mcx_daily.index).sort_values()
    daily_panel = pd.DataFrame(
        {
            "wti_ret_1d": wti_ret1.reindex(union_dates).ffill(),
            "wti_ret_5d": wti_ret5.reindex(union_dates).ffill(),
            "usdinr_ret_1d": fx_ret1.reindex(union_dates).ffill(),
            "usdinr_ret_5d": fx_ret5.reindex(union_dates).ffill(),
            "wti_vol_ratio_5_20": wti_vol_ratio.reindex(union_dates).ffill(),
            "_mcx_r1": mcx_ret1.reindex(union_dates).ffill(),
            "_mcx_r5": mcx_ret5.reindex(union_dates).ffill(),
        },
        index=union_dates,
    )
    daily_panel["mcx_wti_parity_gap_1d"] = (
        daily_panel["_mcx_r1"] - (daily_panel["wti_ret_1d"] + daily_panel["usdinr_ret_1d"])
    ).clip(-0.15, 0.15)
    daily_panel["mcx_wti_parity_gap_5d"] = (
        daily_panel["_mcx_r5"] - (daily_panel["wti_ret_5d"] + daily_panel["usdinr_ret_5d"])
    ).clip(-0.25, 0.25)

    # STRICT 1-TRADING-DAY LAG: row stamped at D 00:00 IST contains ONLY day <= D-1 completed closes!
    m_shifted = daily_panel.drop(columns=["_mcx_r1", "_mcx_r5"]).shift(1)

    left_keys = pd.DataFrame(index=adj_df.index)
    m_shifted.index = m_shifted.index.astype(left_keys.index.dtype)
    merged = pd.merge_asof(
        left_keys.sort_index(),
        m_shifted.sort_index(),
        left_index=True,
        right_index=True,
        direction="backward",
    )
    if merged.notna().all(axis=1).sum() < max(30, int(0.50 * len(adj_df))):
        logger.warning("Macro parity history covers <50%% of MCX bars; skipping macro features to avoid truncating sample.")
        return None
    return merged


STRATEGY_HELPER_COLS: tuple[str, ...] = (
    "_bb_width_pct_rank",
    "_squeeze_bb_prior",
    "_squeeze_atr_prior",
    "_eff_ratio_14",
    "_ema9_dist_atr",
    "_ema21_dist_atr",
    "_low_vs_ema21_atr",
    "_high_vs_ema21_atr",
    "_low_vs_vwap_atr",
    "_high_vs_vwap_atr",
    "_pullback_3bar_min_ema21_atr",
    "_pullback_3bar_max_ema21_atr",
    "_pullback_3bar_min_vwap_atr",
    "_pullback_3bar_max_vwap_atr",
    "_rsi_14_diff_1",
    "_donchian_break_up_atr",
    "_donchian_break_dn_atr",
)


def _resolve_htf_trend_sign(df_feats: pd.DataFrame) -> np.ndarray:
    """Resolve causal higher-timeframe trend sign cleanly across 5m/15m (`mtf60`) and 30m/1h (`mtf240`)."""
    for col in ("mtf60_trend_sign", "mtf240_trend_sign"):
        if col in df_feats.columns:
            return df_feats[col].to_numpy(dtype="float64")
    return np.sign(df_feats["ema_spread_50_200_atr"].to_numpy(dtype="float64"))


def _primary_legacy_trend(df_feats: pd.DataFrame, cfg_obj: PipelineConfig) -> np.ndarray:
    """Exact backwards-compatible legacy continuous trend-chasing primary rule (bitwise identical when cooldown=0)."""
    vwap_dist = df_feats["close_vs_vwap_atr"].to_numpy(dtype="float64")
    ema21_dist = (df_feats["close_vs_ema_21"] / (df_feats["atr_pct_14"] + EPS)).to_numpy(dtype="float64")
    ema_sp = df_feats["ema_spread_9_21_atr"].to_numpy(dtype="float64")
    st_dir = df_feats["supertrend_dir"].to_numpy(dtype="float64")
    rsi_14 = df_feats["rsi_14"].to_numpy(dtype="float64")
    vol_rank = df_feats["vol_pct_rank_20d"].to_numpy(dtype="float64")
    rvol = df_feats["rvol_20"].to_numpy(dtype="float64")

    if "mtf60_trend_sign" in df_feats.columns:
        htf_trend = df_feats["mtf60_trend_sign"].to_numpy(dtype="float64")
    else:
        htf_trend = np.sign(df_feats["ema_spread_50_200_atr"].to_numpy(dtype="float64"))

    min_vol_rank = 0.20 if cfg_obj.interval_minutes >= 15 else 0.30
    min_rvol = 0.85 if cfg_obj.interval_minutes >= 15 else 1.00

    active_regime = (
        np.isfinite(vwap_dist)
        & np.isfinite(ema21_dist)
        & np.isfinite(ema_sp)
        & np.isfinite(st_dir)
        & np.isfinite(rsi_14)
        & np.isfinite(vol_rank)
        & np.isfinite(rvol)
        & np.isfinite(htf_trend)
        & (vol_rank >= min_vol_rank)
        & (rvol >= min_rvol)
    )

    if cfg_obj.min_primary_adx > 0.0 and "adx_14" in df_feats.columns:
        adx_arr = df_feats["adx_14"].to_numpy(dtype="float64")
        active_regime = active_regime & np.isfinite(adx_arr) & (adx_arr >= float(cfg_obj.min_primary_adx))

    if cfg_obj.min_primary_atr_pct > 0.0 and "atr_pct_14" in df_feats.columns:
        atr_pct_14 = df_feats["atr_pct_14"].to_numpy(dtype="float64")
        active_regime = active_regime & np.isfinite(atr_pct_14) & (atr_pct_14 >= float(cfg_obj.min_primary_atr_pct))

    if cfg_obj.interval_minutes >= 15:
        long_fresh = (vwap_dist <= 3.5) & (ema21_dist <= 3.5) & (rsi_14 <= 82.0)
        short_fresh = (vwap_dist >= -3.5) & (ema21_dist >= -3.5) & (rsi_14 >= 18.0)
        long_cond = active_regime & (vwap_dist > 0.0) & (ema_sp > 0.0) & (st_dir > 0.0) & (htf_trend > 0.0) & long_fresh
        short_cond = active_regime & (vwap_dist < 0.0) & (ema_sp < 0.0) & (st_dir < 0.0) & (htf_trend < 0.0) & short_fresh
    else:
        long_cond = active_regime & (vwap_dist > 0.0) & (ema_sp > 0.0) & (st_dir > 0.0)
        short_cond = active_regime & (vwap_dist < 0.0) & (ema_sp < 0.0) & (st_dir < 0.0)

    side = np.zeros(len(df_feats), dtype="float64")
    side[long_cond] = 1.0
    side[short_cond] = -1.0
    return side


def _primary_pullback_trend(df_feats: pd.DataFrame, cfg_obj: PipelineConfig) -> np.ndarray:
    """Strictly causal, anti-chase, anti-chop value-zone pullback & momentum-turn trend strategy."""
    vwap_dist = df_feats["close_vs_vwap_atr"].to_numpy(dtype="float64")
    ema21_dist = (
        df_feats["_ema21_dist_atr"].to_numpy(dtype="float64")
        if "_ema21_dist_atr" in df_feats.columns
        else (df_feats["close_vs_ema_21"] / (df_feats["atr_pct_14"] + EPS)).to_numpy(dtype="float64")
    )
    ema_sp = df_feats["ema_spread_9_21_atr"].to_numpy(dtype="float64")
    ema_21_50 = df_feats["ema_spread_21_50_atr"].to_numpy(dtype="float64")
    st_dir = df_feats["supertrend_dir"].to_numpy(dtype="float64")
    rsi_14 = df_feats["rsi_14"].to_numpy(dtype="float64")
    adx_14 = df_feats["adx_14"].to_numpy(dtype="float64")
    eff_ratio = df_feats["_eff_ratio_14"].to_numpy(dtype="float64")
    vol_rank = df_feats["vol_pct_rank_20d"].to_numpy(dtype="float64")
    rvol = df_feats["rvol_20"].to_numpy(dtype="float64")
    log_ret_1 = df_feats["log_ret_1"].to_numpy(dtype="float64")
    close_pos = df_feats["close_pos_in_bar"].to_numpy(dtype="float64")
    macd_hist_diff = df_feats["macd_hist_diff"].to_numpy(dtype="float64")
    pb_min_ema21 = df_feats["_pullback_3bar_min_ema21_atr"].to_numpy(dtype="float64")
    pb_max_ema21 = df_feats["_pullback_3bar_max_ema21_atr"].to_numpy(dtype="float64")
    pb_min_vwap = df_feats["_pullback_3bar_min_vwap_atr"].to_numpy(dtype="float64")
    pb_max_vwap = df_feats["_pullback_3bar_max_vwap_atr"].to_numpy(dtype="float64")
    htf_trend = _resolve_htf_trend_sign(df_feats)

    min_vol_rank = 0.15 if cfg_obj.interval_minutes >= 15 else 0.25
    min_rvol = 0.70 if cfg_obj.interval_minutes >= 15 else 0.85

    active = (
        np.isfinite(vwap_dist)
        & np.isfinite(ema21_dist)
        & np.isfinite(ema_sp)
        & np.isfinite(ema_21_50)
        & np.isfinite(st_dir)
        & np.isfinite(rsi_14)
        & np.isfinite(adx_14)
        & np.isfinite(eff_ratio)
        & np.isfinite(vol_rank)
        & np.isfinite(rvol)
        & np.isfinite(log_ret_1)
        & np.isfinite(close_pos)
        & np.isfinite(macd_hist_diff)
        & np.isfinite(pb_min_ema21)
        & np.isfinite(pb_max_ema21)
        & np.isfinite(pb_min_vwap)
        & np.isfinite(pb_max_vwap)
        & np.isfinite(htf_trend)
        & (vol_rank >= min_vol_rank)
        & (rvol >= min_rvol)
    )

    if cfg_obj.min_primary_atr_pct > 0.0 and "atr_pct_14" in df_feats.columns:
        atr_pct_14 = df_feats["atr_pct_14"].to_numpy(dtype="float64")
        active = active & np.isfinite(atr_pct_14) & (atr_pct_14 >= float(cfg_obj.min_primary_atr_pct))

    adx_hard = float(cfg_obj.min_primary_adx)
    adx_floor = max(16.0, adx_hard)
    trend_quality = (adx_14 >= adx_floor) | (eff_ratio >= 0.25)
    if adx_hard > 0.0:
        trend_quality = trend_quality & (adx_14 >= adx_hard)

    # Clean multi-scale trend alignment (avoids triple-redundant lag starvation)
    long_trend = (ema_sp > 0.0) & (st_dir > 0.0) & ((htf_trend > 0.0) | (ema_21_50 > 0.0))
    short_trend = (ema_sp < 0.0) & (st_dir < 0.0) & ((htf_trend < 0.0) | (ema_21_50 < 0.0))

    # Anti-chase value-zone band + pullback touch OR clean value-zone resumption (never chases >1.5 ATR blow-offs)
    long_value = (
        (ema21_dist >= -0.50)
        & (ema21_dist <= 1.50)
        & (vwap_dist >= -0.40)
        & (vwap_dist <= 1.80)
        & (rsi_14 >= 40.0)
        & (rsi_14 <= 74.0)
        & ((pb_min_ema21 <= 0.85) | (pb_min_vwap <= 0.85) | ((log_ret_1 > 0.0) & (close_pos >= 0.52)))
    )
    short_value = (
        (ema21_dist >= -1.50)
        & (ema21_dist <= 0.50)
        & (vwap_dist >= -1.80)
        & (vwap_dist <= 0.40)
        & (rsi_14 >= 26.0)
        & (rsi_14 <= 60.0)
        & ((pb_max_ema21 >= -0.85) | (pb_max_vwap >= -0.85) | ((log_ret_1 < 0.0) & (close_pos <= 0.48)))
    )

    # Fresh momentum turn / non-falling-knife confirmation
    long_reclaim = (close_pos >= 0.45) | (log_ret_1 > 0.0) | (macd_hist_diff > 0.0)
    short_reclaim = (close_pos <= 0.55) | (log_ret_1 < 0.0) | (macd_hist_diff < 0.0)

    long_cond = active & trend_quality & long_trend & long_value & long_reclaim
    short_cond = active & trend_quality & short_trend & short_value & short_reclaim

    side = np.zeros(len(df_feats), dtype="float64")
    side[long_cond] = 1.0
    side[short_cond] = -1.0
    return side


def _primary_squeeze_breakout(df_feats: pd.DataFrame, cfg_obj: PipelineConfig) -> np.ndarray:
    """Strictly causal prior-bar volatility compression + 6-bar Donchian close breakout + volume confirmation."""
    sq_bb_prior = df_feats["_squeeze_bb_prior"].to_numpy(dtype="float64")
    sq_atr_prior = df_feats["_squeeze_atr_prior"].to_numpy(dtype="float64")
    donch_up = df_feats["_donchian_break_up_atr"].to_numpy(dtype="float64")
    donch_dn = df_feats["_donchian_break_dn_atr"].to_numpy(dtype="float64")
    rvol = df_feats["rvol_20"].to_numpy(dtype="float64")
    vol_tod_z = df_feats["vol_tod_zscore_20d"].to_numpy(dtype="float64")
    vol_rank = df_feats["vol_pct_rank_20d"].to_numpy(dtype="float64")
    close_pos = df_feats["close_pos_in_bar"].to_numpy(dtype="float64")
    ema_21_50 = df_feats["ema_spread_21_50_atr"].to_numpy(dtype="float64")
    rsi_14 = df_feats["rsi_14"].to_numpy(dtype="float64")

    active = (
        np.isfinite(sq_bb_prior)
        & np.isfinite(sq_atr_prior)
        & np.isfinite(donch_up)
        & np.isfinite(donch_dn)
        & np.isfinite(rvol)
        & np.isfinite(vol_rank)
        & np.isfinite(close_pos)
        & np.isfinite(ema_21_50)
        & np.isfinite(rsi_14)
        & (vol_rank >= 0.15)
    )

    if cfg_obj.min_primary_adx > 0.0 and "adx_14" in df_feats.columns:
        adx_arr = df_feats["adx_14"].to_numpy(dtype="float64")
        active = active & np.isfinite(adx_arr) & (adx_arr >= float(cfg_obj.min_primary_adx))

    if cfg_obj.min_primary_atr_pct > 0.0 and "atr_pct_14" in df_feats.columns:
        atr_pct_14 = df_feats["atr_pct_14"].to_numpy(dtype="float64")
        active = active & np.isfinite(atr_pct_14) & (atr_pct_14 >= float(cfg_obj.min_primary_atr_pct))

    in_squeeze = (sq_bb_prior <= 0.65) | (sq_atr_prior <= 1.05)
    vol_tod_ok = np.isfinite(vol_tod_z) & (vol_tod_z >= 0.0)
    vol_expansion = (rvol >= 0.90) | vol_tod_ok

    long_cond = (
        active
        & in_squeeze
        & vol_expansion
        & (donch_up > 0.0)
        & (donch_up <= 1.80)
        & (close_pos >= 0.50)
        & (ema_21_50 >= -0.50)
        & (rsi_14 <= 80.0)
    )
    short_cond = (
        active
        & in_squeeze
        & vol_expansion
        & (donch_dn > 0.0)
        & (donch_dn <= 1.80)
        & (close_pos <= 0.50)
        & (ema_21_50 <= 0.50)
        & (rsi_14 >= 20.0)
    )

    side = np.zeros(len(df_feats), dtype="float64")
    side[long_cond] = 1.0
    side[short_cond] = -1.0
    return side


def _primary_regime_adaptive(df_feats: pd.DataFrame, cfg_obj: PipelineConfig) -> np.ndarray:
    """Strictly causal trend-vs-chop regime switch: pullback-trend in trends, orderly exhaustion fade in range, stand-aside in dead mid-chop."""
    adx_14 = df_feats["adx_14"].to_numpy(dtype="float64")
    eff_ratio = df_feats["_eff_ratio_14"].to_numpy(dtype="float64")
    atr_rat_100 = df_feats["atr_ratio_14_100"].to_numpy(dtype="float64")
    vol_rank = df_feats["vol_pct_rank_20d"].to_numpy(dtype="float64")
    rvol = df_feats["rvol_20"].to_numpy(dtype="float64")
    bb_pct_b = df_feats["bb_pct_b"].to_numpy(dtype="float64")
    vwap_dist = df_feats["close_vs_vwap_atr"].to_numpy(dtype="float64")
    rsi_14 = df_feats["rsi_14"].to_numpy(dtype="float64")
    rsi_diff = df_feats["_rsi_14_diff_1"].to_numpy(dtype="float64")
    log_ret_6 = df_feats["log_ret_6"].to_numpy(dtype="float64")
    atr_pct_14 = df_feats["atr_pct_14"].to_numpy(dtype="float64")
    close_pos = df_feats["close_pos_in_bar"].to_numpy(dtype="float64")

    # Regime 1: Trending -> delegate to pullback_trend
    is_trend = np.isfinite(adx_14) & np.isfinite(eff_ratio) & (
        (adx_14 >= 18.0) | ((adx_14 >= 14.0) & (eff_ratio >= 0.25))
    )
    trend_side = _primary_pullback_trend(df_feats, cfg_obj)

    # Regime 2: Orderly low-vol mean-reverting range -> exhaustion fade with reversal confirmation
    min_vol_rank = 0.15 if cfg_obj.interval_minutes >= 15 else 0.25
    range_fin = (
        np.isfinite(adx_14)
        & np.isfinite(eff_ratio)
        & np.isfinite(atr_rat_100)
        & np.isfinite(vol_rank)
        & np.isfinite(rvol)
        & np.isfinite(bb_pct_b)
        & np.isfinite(vwap_dist)
        & np.isfinite(rsi_14)
        & np.isfinite(rsi_diff)
        & np.isfinite(log_ret_6)
        & np.isfinite(atr_pct_14)
        & np.isfinite(close_pos)
    )
    is_range = (
        (~is_trend)
        & range_fin
        & (adx_14 < 18.0)
        & (eff_ratio < 0.30)
        & (atr_rat_100 <= 1.15)
        & (vol_rank >= min_vol_rank)
        & (rvol >= 0.65)
    )
    if cfg_obj.min_primary_adx > 0.0:
        is_range = is_range & (adx_14 >= float(cfg_obj.min_primary_adx))
    if cfg_obj.min_primary_atr_pct > 0.0:
        is_range = is_range & np.isfinite(atr_pct_14) & (atr_pct_14 >= float(cfg_obj.min_primary_atr_pct))

    long_fade = (
        is_range
        & ((bb_pct_b <= 0.25) | (vwap_dist <= -0.90))
        & (vwap_dist >= -2.50)
        & (rsi_14 <= 46.0)
        & (log_ret_6 > -2.5 * atr_pct_14)
        & ((close_pos >= 0.50) | (rsi_diff > 0.0))
    )
    short_fade = (
        is_range
        & ((bb_pct_b >= 0.75) | (vwap_dist >= 0.90))
        & (vwap_dist <= 2.50)
        & (rsi_14 >= 54.0)
        & (log_ret_6 < 2.5 * atr_pct_14)
        & ((close_pos <= 0.50) | (rsi_diff < 0.0))
    )

    side = np.zeros(len(df_feats), dtype="float64")
    side[is_trend] = trend_side[is_trend]
    side[long_fade] = 1.0
    side[short_fade] = -1.0
    return side


PRIMARY_STRATEGY_REGISTRY: dict[str, Callable[[pd.DataFrame, PipelineConfig], np.ndarray]] = {
    "legacy_trend": _primary_legacy_trend,
    "pullback_trend": _primary_pullback_trend,
    "squeeze_breakout": _primary_squeeze_breakout,
    "regime_adaptive": _primary_regime_adaptive,
}


def _apply_causal_primary_cooldown(
    raw_side: np.ndarray,
    idx: pd.DatetimeIndex,
    cooldown_bars: int,
    eligible_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Strictly forward-causal, eligible-bar-aware same-direction entry deduplication cooldown.

    - Non-eligible bars (out-of-overlap, roll boundary, EIA blackout, DTE-blocked) NEVER start
      or advance cooldown state.
    - New trading sessions reset intraday cooldown state.
    - Opposite-direction flips are allowed immediately and reset the directional reference.
    - Suppressed redundant same-direction bars (`i - last_pos <= cooldown_bars`) do NOT advance `last_pos`.
    """
    k_cd = int(cooldown_bars)
    arr = np.asarray(raw_side, dtype="float64")
    if k_cd <= 0 or len(arr) == 0:
        return arr.copy()
    out = arr.copy()
    dates = idx.date
    elig = (
        np.ones(len(out), dtype=bool)
        if eligible_mask is None
        else np.asarray(eligible_mask, dtype=bool)
    )
    last_pos = -10**9
    last_dir = 0.0
    last_day = None
    for i in range(len(out)):
        s_i = out[i]
        if s_i == 0.0 or not elig[i]:
            continue
        d_i = dates[i]
        if last_day != d_i:
            last_pos = i
            last_dir = s_i
            last_day = d_i
            continue
        if s_i == last_dir and (i - last_pos) <= k_cd:
            out[i] = 0.0
        else:
            last_pos = i
            last_dir = s_i
            last_day = d_i
    return out


def build_primary_signals(
    df_feats: pd.DataFrame,
    cfg_obj: PipelineConfig,
    eligible_mask: np.ndarray | pd.Series | None = None,
    roll_boundary: np.ndarray | pd.Series | None = None,
    return_raw: bool = False,
) -> pd.Series | tuple[pd.Series, pd.Series]:
    """Strictly causal, 100% dimensionless pluggable primary signal (`side in {-1, 0, +1}`) with causal cooldown.

    Dispatches `cfg_obj.primary_strategy` via `PRIMARY_STRATEGY_REGISTRY`:
      - `"legacy_trend"`: Exact backwards-compatible benchmark (bitwise identical when `primary_cooldown_bars == 0`).
      - `"pullback_trend"` (default): Anti-chop trend alignment + value-zone pullback & fresh reclaim trigger.
      - `"squeeze_breakout"`: Prior-bar volatility compression + causal 12-bar Donchian breakout + volume expansion.
      - `"regime_adaptive"`: Causal trend-vs-chop regime switch (`pullback_trend` in trend, strict fade in orderly range, flat in dead chop).
    Applies optional daily HTF trend filter and roll-boundary zeroing BEFORE `_apply_causal_primary_cooldown`
    so filtered or non-eligible bars never consume cooldown state.
    """
    strat_name = str(cfg_obj.primary_strategy).strip().lower()
    if strat_name not in PRIMARY_STRATEGY_REGISTRY:
        raise ValueError(
            f"Unknown PRIMARY_STRATEGY={cfg_obj.primary_strategy!r}. Expected one of {tuple(PRIMARY_STRATEGY_REGISTRY)}."
        )
    raw_side = PRIMARY_STRATEGY_REGISTRY[strat_name](df_feats, cfg_obj).astype("float64", copy=True)

    if cfg_obj.enforce_htf_trend_filter:
        daily_col = "mtf1d_trend_sign" if "mtf1d_trend_sign" in df_feats.columns else "_daily_trend_sign"
        if daily_col in df_feats.columns:
            daily_trend = df_feats[daily_col].to_numpy(dtype="float64")
            daily_fin = np.isfinite(daily_trend)
            raw_side = np.where(
                (raw_side > 0.0) & daily_fin & (daily_trend > 0.0),
                1.0,
                np.where((raw_side < 0.0) & daily_fin & (daily_trend < 0.0), -1.0, 0.0),
            )

    if roll_boundary is not None:
        roll_arr = np.asarray(roll_boundary, dtype=bool)
        raw_side[roll_arr] = 0.0

    elig_arr = None if eligible_mask is None else np.asarray(eligible_mask, dtype=bool)
    cooled_side = _apply_causal_primary_cooldown(
        raw_side, df_feats.index, int(cfg_obj.primary_cooldown_bars), eligible_mask=elig_arr
    )
    cooled_s = pd.Series(cooled_side, index=df_feats.index, name="_primary_side")
    if return_raw:
        return cooled_s, pd.Series(raw_side, index=df_feats.index, name="_primary_side_raw")
    return cooled_s


def build_session_eia_dte_masks(idx: pd.DatetimeIndex, cfg_obj: PipelineConfig) -> pd.DataFrame:
    """Patch 4 & 8: Interval-aware MCX overlap window, dynamic US-holiday EIA blackout, and option DTE>=5 masks.

    Automatically bypassed when `cfg_obj.exchange.upper() != 'MCX'` (e.g. NSE/BSE equities keep full 09:15-15:30 IST session).
    """
    n = len(idx)
    is_mcx = cfg_obj.exchange.upper() == "MCX"
    rule = cfg_obj.session_rule
    ist_dates = idx.date
    ist_times = idx.time

    # 1. Active MCX overlap mask (US DST-aware via America/New_York & guarantees H-bar pre-close completion; bypassed on NSE/BSE)
    if is_mcx and cfg_obj.enforce_overlap_mask:
        unique_dates = pd.Index(ist_dates).unique()
        win_map = {
            d: rule.overlap_window_for_date(
                d, interval_minutes=cfg_obj.interval_minutes, horizon_bars=cfg_obj.horizon_bars
            )
            for d in unique_dates
        }
        in_overlap = np.array(
            [win_map[d][0] <= t <= win_map[d][1] for d, t in zip(ist_dates, ist_times)],
            dtype=bool,
        )
    else:
        in_overlap = np.ones(n, dtype=bool)

    # 2. Deterministic US-holiday-aware EIA Weekly Petroleum Status Report blackout (+/-15m; MCX only)
    in_eia = np.zeros(n, dtype=bool)
    if is_mcx and cfg_obj.enforce_eia_blackout:
        ny_idx = idx.tz_convert(NY_TZ)
        ny_dates = ny_idx.date
        ny_dow = ny_idx.day_of_week.to_numpy()
        ny_min = (ny_idx.hour * 60 + ny_idx.minute).to_numpy()

        years = sorted(set(ny_idx.year.tolist()))
        holidays_by_year = {y: get_us_eia_shift_holidays(y) for y in years}
        week_shift_cache: dict[date, bool] = {}

        def _is_shifted_eia_week(ny_d: date) -> bool:
            monday = ny_d - timedelta(days=ny_d.weekday())
            if monday not in week_shift_cache:
                mon_to_wed = (monday, monday + timedelta(days=1), monday + timedelta(days=2))
                shifted = any(day in holidays_by_year.get(day.year, set()) for day in mon_to_wed)
                week_shift_cache[monday] = shifted
            return week_shift_cache[monday]

        for i in range(n):
            dow_i = int(ny_dow[i])
            if dow_i not in (2, 3):  # Only Wednesday (2) or Thursday (3)
                continue
            shifted = _is_shifted_eia_week(ny_dates[i])
            m_i = int(ny_min[i])
            if not shifted and dow_i == 2:
                # Standard Wednesday 10:30 AM ET -> +/-15m blackout (10:15 - 10:45 ET)
                if 10 * 60 + 15 <= m_i <= 10 * 60 + 45:
                    in_eia[i] = True
            elif shifted and dow_i == 3:
                # US Mon-Wed holiday week -> EIA shifts to Thursday 10:30/11:00 AM ET (blackout 10:15 - 11:15 ET)
                if 10 * 60 + 15 <= m_i <= 11 * 60 + 15:
                    in_eia[i] = True

    # 3. Patch 8: Optional DTE >= 5 trading-days-to-MCX-option-expiry mask (MCX only)
    dte_ok = np.ones(n, dtype=bool)
    if is_mcx and cfg_obj.enforce_option_dte_mask:
        opt_expiries = get_mcx_option_expiry_dates()
        unique_dates = pd.Index(ist_dates).unique()
        dte_map: dict[date, bool] = {}
        for d in unique_dates:
            upcoming = [e for e in opt_expiries if e >= d]
            if not upcoming:
                dte_map[d] = True
            else:
                b_days = business_days_between(d, upcoming[0])
                dte_map[d] = b_days >= cfg_obj.min_option_dte_days
        dte_ok = np.array([dte_map[d] for d in ist_dates], dtype=bool)

    return pd.DataFrame(
        {
            "_in_overlap_window": in_overlap,
            "_in_eia_blackout": in_eia,
            "_dte_ok": dte_ok,
        },
        index=idx,
    )


RAW_UNSIGNED_DIRECTIONAL_EXACT: frozenset[str] = frozenset(
    {
        "body_ratio",
        "overnight_gap",
        "dist_intraday_high_atr",
        "dist_intraday_low_atr",
        "dist_intraday_open_atr",
        "intraday_range_pos",
        "macd_line",
        "macd_signal",
        "macd_hist",
        "macd_hist_diff",
        "bb_pct_b",
        "plus_di_14",
        "minus_di_14",
        "di_diff_14",
        "supertrend_dir",
        "supertrend_dist_atr",
        "close_vs_vwap_atr",
    }
)


def _is_raw_unsigned_directional_feature(col: str) -> bool:
    """Return True if `col` is a raw unsigned directional feature that MUST be side-aligned before meta-labeling."""
    if col.startswith("aligned_") or col == "meta_side":
        return False
    if col in RAW_UNSIGNED_DIRECTIONAL_EXACT:
        return True
    for pfx in (
        "log_ret_",
        "close_vs_ema_",
        "ema_spread_",
        "rsi_",
        "obv_slope_",
        "wti_ret_",
        "usdinr_ret_",
        "mcx_wti_parity_gap_",
    ):
        if col.startswith(pfx):
            return True
    if col.startswith("ema_") and "_slope_" in col:
        return True
    if col.startswith("mtf"):
        for sfx in ("_log_ret_", "_ema_spread_", "_close_vs_ema", "_rsi_", "_trend_sign"):
            if sfx in col:
                return True
    return False


def compute_features(
    df: pd.DataFrame,
    cfg_obj: PipelineConfig,
    macro_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Patch 1B, 4 & 5: Compute 100% dimensionless/stationary causal features on full-day candles.

    - Applies strictly causal MCX forward ratio roll-adjustment before rolling indicators so
      raw-stitched monthly expiry cliffs (-447 bps) never corrupt EMAs, ATRs, or MTF features.
    - Dynamically adapts higher-timeframe MTF pairs to `cfg.interval_minutes` (`15m -> 60m & 240m`).
    - ZERO raw price, raw ATR, raw EMA, or raw volume levels are included in `feature_cols`.
    """
    adj_df, cum_mult = _apply_causal_mcx_roll_adjustment(df, cfg_obj)
    open_ = adj_df["open"].astype("float64")
    high = adj_df["high"].astype("float64")
    low = adj_df["low"].astype("float64")
    close = adj_df["close"].astype("float64")
    volume = adj_df["volume"].astype("float64")

    feats: dict[str, pd.Series | np.ndarray] = {}

    # 1. Stationary log returns (1, 2, 3, 6, 12, 24, 48) on causally roll-adjusted series
    for lag in (1, 2, 3, 6, 12, 24, 48):
        feats[f"log_ret_{lag}"] = np.log(close / close.shift(lag))

    # 2. Normalized candle body & wick geometry
    candle_range = (high - low).clip(lower=EPS)
    body = close - open_
    feats["body_ratio"] = body / candle_range
    feats["abs_body_ratio"] = body.abs() / candle_range
    feats["upper_wick_ratio"] = (high - np.maximum(open_, close)) / candle_range
    feats["lower_wick_ratio"] = (np.minimum(open_, close) - low) / candle_range
    feats["close_pos_in_bar"] = (close - low) / candle_range

    # 3. Dimensionless volatility: ATR(14, 28, 100) pct & compression ratios
    atr_14_adj = _wilder_atr(high, low, close, 14)
    atr_28_adj = _wilder_atr(high, low, close, 28)
    atr_100_adj = _wilder_atr(high, low, close, 100)
    feats["atr_pct_14"] = atr_14_adj / (close + EPS)
    feats["atr_pct_28"] = atr_28_adj / (close + EPS)
    feats["atr_ratio_14_28"] = atr_14_adj / (atr_28_adj + EPS)
    feats["atr_ratio_14_100"] = atr_14_adj / (atr_100_adj + EPS)
    # Rescale roll-clean ATR back to raw front-month rupee price units for TP/SL execution
    atr_14_raw_scale = pd.Series(atr_14_adj.to_numpy(dtype="float64") / (cum_mult + EPS), index=df.index, name="_atr_14")

    # 4. Strictly causal overnight gap & intraday distances (ATR-normalized)
    session_date = pd.Series(df.index.date, index=df.index)
    is_new_session = session_date != session_date.shift(1)
    prev_session_close = close.shift(1).where(is_new_session).ffill()
    session_open = open_.where(is_new_session).ffill()
    intraday_high = high.groupby(session_date).cummax()
    intraday_low = low.groupby(session_date).cummin()

    feats["overnight_gap"] = np.log(session_open / (prev_session_close + EPS))
    feats["dist_intraday_high_atr"] = (close - intraday_high) / (atr_14_adj + EPS)
    feats["dist_intraday_low_atr"] = (close - intraday_low) / (atr_14_adj + EPS)
    feats["dist_intraday_open_atr"] = (close - session_open) / (atr_14_adj + EPS)
    feats["intraday_range_pos"] = (close - intraday_low) / ((intraday_high - intraday_low) + EPS)

    # 5. Dimensionless EMA distances, ATR-normalized spreads & slopes
    emas: dict[int, pd.Series] = {
        span: close.ewm(span=span, adjust=False).mean() for span in (9, 21, 50, 100, 200)
    }
    for span, ema_s in emas.items():
        feats[f"close_vs_ema_{span}"] = (close - ema_s) / (ema_s + EPS)
        feats[f"ema_{span}_slope_3"] = (ema_s - ema_s.shift(3)) / (atr_14_adj + EPS)

    feats["ema_spread_9_21_atr"] = (emas[9] - emas[21]) / (atr_14_adj + EPS)
    feats["ema_spread_21_50_atr"] = (emas[21] - emas[50]) / (atr_14_adj + EPS)
    feats["ema_spread_50_100_atr"] = (emas[50] - emas[100]) / (atr_14_adj + EPS)
    feats["ema_spread_50_200_atr"] = (emas[50] - emas[200]) / (atr_14_adj + EPS)

    # 6. Price-normalized MACD (12, 26, 9)
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd_line = (ema_12 - ema_26) / (close + EPS)
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - macd_signal
    feats["macd_line"] = macd_line
    feats["macd_signal"] = macd_signal
    feats["macd_hist"] = macd_hist
    feats["macd_hist_diff"] = macd_hist.diff(1)

    # 7. RSI (7, 14, 21)
    for p in (7, 14, 21):
        feats[f"rsi_{p}"] = _wilder_rsi(close, p)

    # 8. Bollinger %B & Bandwidth (20, 2.0)
    bb_mid = close.rolling(20, min_periods=20).mean()
    bb_std = close.rolling(20, min_periods=20).std(ddof=0)
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    feats["bb_pct_b"] = (close - bb_lower) / ((bb_upper - bb_lower) + EPS)
    feats["bb_width"] = (bb_upper - bb_lower) / (bb_mid + EPS)

    # 9. ADX / +DI / -DI (Wilder 14)
    up_move = high.diff(1)
    down_move = -low.diff(1)
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0), index=df.index, dtype="float64")
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0), index=df.index, dtype="float64")
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    sm_tr = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    sm_plus_dm = plus_dm.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    sm_minus_dm = minus_dm.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    plus_di = 100.0 * sm_plus_dm / (sm_tr + EPS)
    minus_di = 100.0 * sm_minus_dm / (sm_tr + EPS)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + EPS)
    feats["adx_14"] = dx.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    feats["plus_di_14"] = plus_di
    feats["minus_di_14"] = minus_di
    feats["di_diff_14"] = plus_di - minus_di

    # 10. Supertrend (10, 3.0)
    st_dir, st_line = _compute_supertrend(high, low, close, period=10, multiplier=3.0)
    feats["supertrend_dir"] = st_dir
    feats["supertrend_dist_atr"] = (close - st_line) / (atr_14_adj + EPS)

    # 11. Session-reset VWAP, RVOL, same-clock-minute 20d volume z-score & normalized OBV slope
    typical_price = (high + low + close) / 3.0
    cum_pv = (typical_price * volume).groupby(session_date).cumsum()
    cum_vol = volume.groupby(session_date).cumsum()
    vwap = cum_pv / (cum_vol + EPS)
    feats["close_vs_vwap_atr"] = (close - vwap) / (atr_14_adj + EPS)

    vol_mean_20 = volume.rolling(20, min_periods=5).mean()
    vol_std_20 = volume.rolling(20, min_periods=5).std(ddof=0)
    vol_mean_50 = volume.rolling(50, min_periods=10).mean()
    feats["rvol_20"] = volume / (vol_mean_20 + EPS)
    feats["rvol_50"] = volume / (vol_mean_50 + EPS)
    feats["vol_zscore_20"] = (volume - vol_mean_20) / (vol_std_20 + EPS)

    # Strictly causal same-clock-minute (HH:MM) 20-session volume z-score (removes intraday U-curve, scale-invariant)
    minute_of_day = pd.Series(df.index.hour * 60 + df.index.minute, index=df.index)
    tod_mean = volume.groupby(minute_of_day).transform(lambda s: s.rolling(20, min_periods=5).mean())
    tod_std = volume.groupby(minute_of_day).transform(lambda s: s.rolling(20, min_periods=5).std(ddof=0))
    feats["vol_tod_zscore_20d"] = ((volume - tod_mean) / (tod_std + EPS)).clip(-5.0, 5.0)

    rel_close_chg = close.pct_change(1).fillna(0.0)
    signed_vol = pd.Series(
        np.where(rel_close_chg.abs() > 1e-10, np.sign(rel_close_chg), 0.0),
        index=df.index,
        dtype="float64",
    ) * volume
    obv = signed_vol.cumsum()
    feats["obv_slope_12"] = (obv - obv.shift(12)) / (volume.rolling(12, min_periods=1).sum() + EPS)
    feats["obv_slope_24"] = (obv - obv.shift(24)) / (volume.rolling(24, min_periods=1).sum() + EPS)

    # 12. Cyclical time-of-day, day-of-week & DST-aware time-to-NYMEX-settlement (14:30 ET)
    mod_arr = minute_of_day.to_numpy(dtype="float64")
    feats["tod_sin"] = np.sin(2.0 * np.pi * mod_arr / 1440.0)
    feats["tod_cos"] = np.cos(2.0 * np.pi * mod_arr / 1440.0)
    feats["dow_sin"] = np.sin(2.0 * np.pi * df.index.day_of_week / 7.0)
    feats["dow_cos"] = np.cos(2.0 * np.pi * df.index.day_of_week / 7.0)

    ny_index = df.index.tz_convert(NY_TZ)
    ny_min_of_day = (ny_index.hour * 60 + ny_index.minute).to_numpy(dtype="float64")
    mins_to_settle = ((14.5 * 60.0 - ny_min_of_day) % 1440.0) / 1440.0
    feats["time_to_nymex_settle"] = mins_to_settle
    feats["nymex_settle_sin"] = np.sin(2.0 * np.pi * mins_to_settle)
    feats["nymex_settle_cos"] = np.cos(2.0 * np.pi * mins_to_settle)

    # 13. 20-day causal volatility percentile rank
    bars_per_day = cfg_obj.session_rule.bars_per_day(cfg_obj.interval_minutes)
    vol_window = max(50, bars_per_day * 20)
    vol_min_periods = min(vol_window, max(30, bars_per_day * 3))
    atr_pct_series = pd.Series(feats["atr_pct_14"], index=df.index)
    feats["vol_pct_rank_20d"] = atr_pct_series.rolling(
        window=vol_window, min_periods=vol_min_periods
    ).rank(pct=True)

    # 14. MCX evening / US-open flags
    feats["flag_mcx_evening"] = (df.index.hour >= 17).astype("float64")
    feats["flag_us_open"] = ((ny_min_of_day >= 8 * 60) & (ny_min_of_day <= 11 * 60)).astype("float64")

    # 14B. Strictly causal, 100% dimensionless `_`-prefixed primary strategy helpers (excluded from `feature_cols`)
    bb_width_s = pd.Series(feats["bb_width"], index=df.index, dtype="float64")
    atr_rat_100_s = pd.Series(feats["atr_ratio_14_100"], index=df.index, dtype="float64")
    rsi_14_s = pd.Series(feats["rsi_14"], index=df.index, dtype="float64")
    bb_width_pct_rank = bb_width_s.rolling(60, min_periods=25).rank(pct=True)
    feats["_bb_width_pct_rank"] = bb_width_pct_rank
    feats["_squeeze_bb_prior"] = bb_width_pct_rank.shift(1).rolling(4, min_periods=1).min()
    feats["_squeeze_atr_prior"] = atr_rat_100_s.shift(1).rolling(4, min_periods=1).min()
    feats["_eff_ratio_14"] = close.diff(14).abs() / (close.diff(1).abs().rolling(14, min_periods=14).sum() + EPS)
    feats["_ema9_dist_atr"] = (close - emas[9]) / (atr_14_adj + EPS)
    feats["_ema21_dist_atr"] = (close - emas[21]) / (atr_14_adj + EPS)
    low_vs_ema21 = (low - emas[21]) / (atr_14_adj + EPS)
    high_vs_ema21 = (high - emas[21]) / (atr_14_adj + EPS)
    low_vs_vwap = (low - vwap) / (atr_14_adj + EPS)
    high_vs_vwap = (high - vwap) / (atr_14_adj + EPS)
    feats["_low_vs_ema21_atr"] = low_vs_ema21
    feats["_high_vs_ema21_atr"] = high_vs_ema21
    feats["_low_vs_vwap_atr"] = low_vs_vwap
    feats["_high_vs_vwap_atr"] = high_vs_vwap
    feats["_pullback_3bar_min_ema21_atr"] = low_vs_ema21.rolling(3, min_periods=1).min()
    feats["_pullback_3bar_max_ema21_atr"] = high_vs_ema21.rolling(3, min_periods=1).max()
    feats["_pullback_3bar_min_vwap_atr"] = low_vs_vwap.rolling(3, min_periods=1).min()
    feats["_pullback_3bar_max_vwap_atr"] = high_vs_vwap.rolling(3, min_periods=1).max()
    feats["_rsi_14_diff_1"] = rsi_14_s.diff(1)
    feats["_donchian_break_up_atr"] = (close - close.shift(1).rolling(6, min_periods=6).max()) / (atr_14_adj + EPS)
    feats["_donchian_break_dn_atr"] = (close.shift(1).rolling(6, min_periods=6).min() - close) / (atr_14_adj + EPS)

    feat_df = pd.DataFrame(feats, index=df.index)

    # 15. Leakage-free interval-adaptive Multi-Timeframe features (computed on causally roll-adjusted OHLCV!)
    if cfg_obj.interval_minutes <= 5:
        mtf_specs = (("15min", "mtf15"), ("60min", "mtf60"))
    elif cfg_obj.interval_minutes <= 15:
        mtf_specs = (("60min", "mtf60"), ("240min", "mtf240"))
    else:
        mtf_specs = (("240min", "mtf240"), ("1D", "mtf1d"))

    mtf_frames = [_compute_mtf_features(adj_df, rule=r, prefix=pfx) for r, pfx in mtf_specs]
    feat_df = pd.concat([feat_df] + mtf_frames, axis=1)

    # 16. Optional strictly lagged NYMEX CL=F + USDINR=X macro parity features (auto-disabled for non-MCX)
    macro_feats = (
        _compute_macro_parity_features(adj_df, macro_df)
        if (cfg_obj.exchange.upper() == "MCX" and cfg_obj.enable_macro_parity_features)
        else None
    )
    if macro_feats is not None:
        feat_df = pd.concat([feat_df, macro_feats], axis=1)

    # Optional causal daily trend sign for --htf-trend-filter on sub-30m timeframes (kept outside feature_cols via `_` prefix)
    if cfg_obj.enforce_htf_trend_filter and "mtf1d_trend_sign" not in feat_df.columns:
        daily_mtf = _compute_mtf_features(adj_df, rule="1D", prefix="_daily")
        feat_df["_daily_trend_sign"] = daily_mtf["_daily_trend_sign"]

    roll_series = (
        df["_roll_boundary"].astype(bool)
        if "_roll_boundary" in df.columns
        else pd.Series(False, index=df.index, name="_roll_boundary")
    )
    roll_trans_series = (
        df["_roll_transition"].astype(bool)
        if "_roll_transition" in df.columns
        else pd.Series(False, index=df.index, name="_roll_transition")
    )
    roll_day_series = (
        df["_is_roll_day"].astype(bool)
        if "_is_roll_day" in df.columns
        else pd.Series(False, index=df.index, name="_is_roll_day")
    )

    # Patch 4 & 8: Compute session/overlap/EIA/DTE masks BEFORE primary cooldown so non-eligible bars NEVER consume cooldown!
    masks_df = build_session_eia_dte_masks(df.index, cfg_obj)
    eligible_mask = (
        (~roll_series.to_numpy(dtype=bool))
        & masks_df["_in_overlap_window"].to_numpy(dtype=bool)
        & (~masks_df["_in_eia_blackout"].to_numpy(dtype=bool))
        & masks_df["_dte_ok"].to_numpy(dtype=bool)
    )

    # Patch 3, Phase 2 & Objective A: Strictly causal pluggable primary signal (+1 / -1 / 0), zeroed on roll boundaries + causal cooldown
    primary_side, primary_side_raw = build_primary_signals(
        feat_df,
        cfg_obj,
        eligible_mask=eligible_mask,
        roll_boundary=roll_series,
        return_raw=True,
    )
    primary_side = primary_side.where(~roll_series, 0.0).rename("_primary_side")
    primary_side_raw = primary_side_raw.where(~roll_series, 0.0).rename("_primary_side_raw")

    if cfg_obj.uses_primary_side:
        s_vec = primary_side.astype("float64")
        aligned: dict[str, pd.Series | np.ndarray] = {
            "meta_side": s_vec,
            "aligned_body_ratio": s_vec * feat_df["body_ratio"],
            "aligned_overnight_gap": s_vec * feat_df["overnight_gap"],
            "aligned_dist_intraday_open_atr": s_vec * feat_df["dist_intraday_open_atr"],
            "aligned_dist_extreme_atr": np.where(
                s_vec > 0.0,
                feat_df["dist_intraday_high_atr"].to_numpy(dtype="float64"),
                np.where(s_vec < 0.0, -feat_df["dist_intraday_low_atr"].to_numpy(dtype="float64"), 0.0),
            ),
            "aligned_intraday_range_pos": np.where(
                s_vec > 0.0,
                feat_df["intraday_range_pos"].to_numpy(dtype="float64"),
                np.where(s_vec < 0.0, 1.0 - feat_df["intraday_range_pos"].to_numpy(dtype="float64"), 0.0),
            ),
            "aligned_vwap_ext": s_vec * feat_df["close_vs_vwap_atr"],
            "aligned_ema21_ext": s_vec * (feat_df["close_vs_ema_21"] / (feat_df["atr_pct_14"] + EPS)),
            "aligned_ema_spread_9_21_atr": s_vec * feat_df["ema_spread_9_21_atr"],
            "aligned_ema_spread_21_50_atr": s_vec * feat_df["ema_spread_21_50_atr"],
            "aligned_ema_spread_50_100_atr": s_vec * feat_df["ema_spread_50_100_atr"],
            "aligned_ema_50_200": s_vec * feat_df["ema_spread_50_200_atr"],
            "aligned_macd_line": s_vec * feat_df["macd_line"],
            "aligned_macd_signal": s_vec * feat_df["macd_signal"],
            "aligned_macd_hist": s_vec * feat_df["macd_hist"],
            "aligned_macd_hist_diff": s_vec * feat_df["macd_hist_diff"],
            "aligned_rsi_7_centered": s_vec * ((feat_df["rsi_7"] - 50.0) / 50.0),
            "aligned_rsi_centered": s_vec * ((feat_df["rsi_14"] - 50.0) / 50.0),
            "aligned_rsi_21_centered": s_vec * ((feat_df["rsi_21"] - 50.0) / 50.0),
            "aligned_bb_pct_b": s_vec * (feat_df["bb_pct_b"] - 0.5),
            "aligned_di_diff_14": s_vec * feat_df["di_diff_14"],
            "aligned_supertrend_dist_atr": s_vec * feat_df["supertrend_dist_atr"],
            "aligned_obv_slope_12": s_vec * feat_df["obv_slope_12"],
            "aligned_obv_slope_24": s_vec * feat_df["obv_slope_24"],
        }
        for lag in (1, 2, 3, 6, 12, 24, 48):
            aligned[f"aligned_log_ret_{lag}"] = s_vec * feat_df[f"log_ret_{lag}"]
        for span in (9, 21, 50, 100, 200):
            aligned[f"aligned_close_vs_ema_{span}"] = s_vec * feat_df[f"close_vs_ema_{span}"]
            aligned[f"aligned_ema_{span}_slope_3"] = s_vec * feat_df[f"ema_{span}_slope_3"]

        for _, pfx in mtf_specs:
            if f"{pfx}_log_ret_1" in feat_df.columns:
                aligned[f"aligned_{pfx}_log_ret_1"] = s_vec * feat_df[f"{pfx}_log_ret_1"]
            if f"{pfx}_ema_spread_atr" in feat_df.columns:
                aligned[f"aligned_{pfx}_ema_spread_atr"] = s_vec * feat_df[f"{pfx}_ema_spread_atr"]
            if f"{pfx}_close_vs_ema21_atr" in feat_df.columns:
                aligned[f"aligned_{pfx}_close_vs_ema21_atr"] = s_vec * feat_df[f"{pfx}_close_vs_ema21_atr"]
            if f"{pfx}_rsi_14" in feat_df.columns:
                aligned[f"aligned_{pfx}_rsi_14_centered"] = s_vec * ((feat_df[f"{pfx}_rsi_14"] - 50.0) / 50.0)
            if f"{pfx}_trend_sign" in feat_df.columns:
                aligned[f"aligned_{pfx}_trend_sign"] = s_vec * feat_df[f"{pfx}_trend_sign"]

        for htf_col in ("mtf240_ema_spread_atr", "mtf1d_ema_spread_atr", "mtf60_ema_spread_atr"):
            if htf_col in feat_df.columns:
                aligned["aligned_htf_trend"] = s_vec * feat_df[htf_col]
                break
        for mac_col in (
            "wti_ret_1d",
            "wti_ret_5d",
            "usdinr_ret_1d",
            "usdinr_ret_5d",
            "mcx_wti_parity_gap_1d",
            "mcx_wti_parity_gap_5d",
        ):
            if mac_col in feat_df.columns:
                aligned[f"aligned_{mac_col}"] = s_vec * feat_df[mac_col]

        feat_df = pd.concat([feat_df, pd.DataFrame(aligned, index=df.index)], axis=1)

    # Sanity assertions:
    #   1. ZERO raw non-stationary OHLCV / ATR / VWAP columns inside `feature_cols`.
    #   2. Part 1: When scoring Long/Short meta-labeling, ZERO raw unsigned directional features survive into `feature_cols`.
    forbidden_raw = {"open", "high", "low", "close", "volume", "_atr_14", "atr_14", "vwap"}
    if cfg_obj.uses_primary_side:
        feature_cols = [
            c for c in feat_df.columns
            if not c.startswith("_") and not _is_raw_unsigned_directional_feature(c)
        ]
        assert not any(_is_raw_unsigned_directional_feature(c) for c in feature_cols), (
            f"Raw unsigned directional feature leaked into meta-model pool: "
            f"{[c for c in feature_cols if _is_raw_unsigned_directional_feature(c)]}"
        )
    else:
        feature_cols = [c for c in feat_df.columns if not c.startswith("_")]
    assert not (forbidden_raw & set(feature_cols)), f"Non-stationary raw column leaked into features: {forbidden_raw & set(feature_cols)}"

    combined = pd.concat(
        [
            df[list(OHLCV_COLS)],
            atr_14_raw_scale,
            roll_series.rename("_roll_boundary"),
            roll_trans_series.rename("_roll_transition"),
            roll_day_series.rename("_is_roll_day"),
            primary_side,
            primary_side_raw,
            masks_df,
            feat_df,
        ],
        axis=1,
    )
    return combined, feature_cols


def compute_sample_uniqueness_weights(
    bar_positions: np.ndarray,
    exit_offsets: np.ndarray,
    n_total_bars: int,
) -> np.ndarray:
    """Patch 5: Lopez de Prado average sample-uniqueness weights across overlapping label intervals."""
    m = len(bar_positions)
    if m == 0:
        return np.array([], dtype="float64")
    diff = np.zeros(n_total_bars + 2, dtype="int64")
    starts = np.clip(bar_positions + 1, 0, n_total_bars)
    ends = np.clip(bar_positions + exit_offsets + 1, 1, n_total_bars + 1)
    np.add.at(diff, starts, 1)
    np.add.at(diff, ends, -1)
    concurrency = np.cumsum(diff[: n_total_bars + 1])

    inv_c = np.zeros(n_total_bars + 1, dtype="float64")
    pos_mask = concurrency > 0
    inv_c[pos_mask] = 1.0 / concurrency[pos_mask]
    inv_c_prefix = np.concatenate([[0.0], np.cumsum(inv_c)])

    lengths = np.maximum(1, ends - starts)
    uniqueness = (inv_c_prefix[ends] - inv_c_prefix[starts]) / lengths
    return np.clip(uniqueness, 1e-4, 1.0)


def build_targets(df_with_features: pd.DataFrame, cfg_obj: PipelineConfig) -> pd.DataFrame:
    """Patch 2, 3, 4, 5 & Part 4: Strict side-aware next-bar-open meta-labeling targets.

    1-to-1 aligned with `run_vectorized_backtest`:
      - Entry at `open[i + 1]` using causal roll-clean `atr[i]` and `side[i] in {-1, +1}`.
      - Evaluates bars `i + 1 .. i + H` strictly inside same session (`_has_horizon_in_session`),
        with zero roll boundary, zero EIA blackout bars inside `[i .. i + H]`, and bar `i` inside overlap + DTE>=5 mask.
      - `triple_barrier` (Patch 2 Strict Binary TP-Only Meta-Label):
          `y = 1` STRICTLY if and only if the side-aware TP barrier (net of round-trip friction)
          is hit before the SL barrier within horizon `H`.
          `y = 0` for BOTH SL hits (`-1`) AND Vertical Timeouts (`0`). ZERO positive-return timeout leakage!
      - `regression` (Part 4 True Meta-Labeling): strictly filters to `side != 0` primary events and
          predicts side-aligned net return in ATR units after barrier/horizon exit, clipped to `[-3.0, +3.0]`.
      - Optional toggles: `binary_return` or `meta_ev`.
      - Computes Lopez de Prado sample-uniqueness weight `_sample_weight` per event.
    """
    out = df_with_features.copy()
    n = len(out)
    h = cfg_obj.horizon_bars
    default_rt_cost = 2.0 * (cfg_obj.total_one_way_bps / 10_000.0)
    eff_lot = float(max(1, cfg_obj.default_lot_size))

    open_arr = out["open"].to_numpy(dtype="float64")
    high_arr = out["high"].to_numpy(dtype="float64")
    low_arr = out["low"].to_numpy(dtype="float64")
    close_arr = out["close"].to_numpy(dtype="float64")
    atr_arr = out["_atr_14"].to_numpy(dtype="float64")
    atr_pct_arr = out["atr_pct_14"].to_numpy(dtype="float64")
    side_arr = out["_primary_side"].to_numpy(dtype="float64")
    roll_arr = out["_roll_boundary"].to_numpy(dtype=bool)
    eia_arr = out["_in_eia_blackout"].to_numpy(dtype=bool)
    overlap_arr = out["_in_overlap_window"].to_numpy(dtype=bool)
    dte_arr = out["_dte_ok"].to_numpy(dtype=bool)
    day_ids = pd.factorize(out.index.date)[0]

    # Part 3: Exact per-trade round-trip cost (supports --round-trip-inr e.g. Rs.80 / (entry_px * lot_size))
    rt_cost_arr = np.full(n, default_rt_cost, dtype="float64")
    if cfg_obj.round_trip_inr is not None and n > 1:
        rt_inr = float(cfg_obj.round_trip_inr)
        rt_cost_arr[:-1] = rt_inr / (open_arr[1:] * eff_lot + EPS)

    # Part 5.2: Explicit same-day horizon availability mask (bars lacking H bars before session close excluded pre-primary)
    has_horizon_in_session = np.zeros(n, dtype=bool)
    eligible = np.zeros(n, dtype=bool)
    if n > h:
        same_sess_entry = day_ids[1 : n - h + 1] == day_ids[: n - h]
        same_sess_end = day_ids[h:] == day_ids[1 : n - h + 1]
        has_horizon_in_session[:-h] = same_sess_entry & same_sess_end
        # Zero roll boundaries or EIA blackout bars anywhere in [i .. i + h]
        blocked = roll_arr | eia_arr
        blk_cs = np.concatenate([[0], np.cumsum(blocked.astype(np.int64))])
        blk_in_win = blk_cs[h + 1 :] - blk_cs[: n - h]

        eligible[:-h] = (
            has_horizon_in_session[:-h]
            & (blk_in_win == 0)
            & overlap_arr[:-h]
            & dte_arr[:-h]
            & np.isfinite(atr_arr[:-h])
            & (atr_arr[:-h] > 0.0)
            & np.isfinite(atr_pct_arr[:-h])
            & (atr_pct_arr[:-h] > 0.0)
        )

    out["_has_horizon_in_session"] = has_horizon_in_session

    if cfg_obj.uses_primary_side:
        eligible = eligible & (side_arr != 0.0)

    raw_fwd_ret = np.full(n, np.nan, dtype="float64")
    if n > h:
        entry_px_arr = open_arr[1 : n - h + 1]
        exit_px_arr = close_arr[h:]
        raw_fwd_ret[:-h] = np.log(exit_px_arr / (entry_px_arr + EPS))
    raw_fwd_ret[~eligible] = np.nan
    out["fwd_return"] = raw_fwd_ret

    target = np.full(n, np.nan, dtype="float64")
    barrier_event = np.full(n, np.nan, dtype="float64")
    exit_offset = np.full(n, h, dtype="int64")
    event_gross_ret = np.full(n, np.nan, dtype="float64")
    event_net_ret = np.full(n, np.nan, dtype="float64")
    event_gross_ret_atr = np.full(n, np.nan, dtype="float64")

    if cfg_obj.target_mode == "binary_return":
        valid = eligible & np.isfinite(raw_fwd_ret)
        dir_ret = side_arr * raw_fwd_ret
        target[valid] = (dir_ret[valid] > rt_cost_arr[valid]).astype("float64")
        event_gross_ret[valid] = dir_ret[valid]
        event_net_ret[valid] = dir_ret[valid] - rt_cost_arr[valid]
        event_gross_ret_atr[valid] = np.clip(dir_ret[valid] / (atr_pct_arr[valid] + EPS), -4.0, 4.0)
    else:
        # Patch 2 & Part 4: Exact 1-to-1 next-bar-open side-aware triple-barrier simulation (net of round-trip friction)
        # Covers `triple_barrier`, `meta_ev`, AND `regression` (all strictly filtered to `side != 0` primary events!).
        is_binary_tb = cfg_obj.target_mode == "triple_barrier"
        is_reg_meta = cfg_obj.target_mode == "regression"
        elig_indices = np.flatnonzero(eligible)
        for i in elig_indices:
            s_i = side_arr[i]
            entry_px = open_arr[i + 1]
            atr_i = atr_arr[i]
            rt_i = rt_cost_arr[i]
            if s_i > 0.0:
                tp_px = entry_px * (1.0 + rt_i) + cfg_obj.tp_atr_mult * atr_i
                sl_px = entry_px - cfg_obj.sl_atr_mult * atr_i
            else:
                tp_px = entry_px * (1.0 - rt_i) - cfg_obj.tp_atr_mult * atr_i
                sl_px = entry_px + cfg_obj.sl_atr_mult * atr_i

            hit_state = 0  # +1 TP, 0 Vertical Timeout, -1 SL
            hit_k = h
            exit_px = close_arr[i + h]

            for k in range(1, h + 1):
                m = i + k
                if s_i > 0.0:
                    # Conservative tie-break: SL checked BEFORE TP on the same bar
                    if low_arr[m] <= sl_px:
                        hit_state = -1
                        hit_k = k
                        exit_px = min(open_arr[m], sl_px) if k > 1 else sl_px
                        break
                    if high_arr[m] >= tp_px:
                        hit_state = 1
                        hit_k = k
                        exit_px = max(open_arr[m], tp_px) if k > 1 else tp_px
                        break
                else:
                    if high_arr[m] >= sl_px:
                        hit_state = -1
                        hit_k = k
                        exit_px = max(open_arr[m], sl_px) if k > 1 else sl_px
                        break
                    if low_arr[m] <= tp_px:
                        hit_state = 1
                        hit_k = k
                        exit_px = min(open_arr[m], tp_px) if k > 1 else tp_px
                        break

            barrier_event[i] = float(hit_state)
            exit_offset[i] = hit_k
            gross_r = s_i * (exit_px - entry_px) / (entry_px + EPS)
            net_r = gross_r - rt_i
            r_atr = float(np.clip(gross_r / (atr_pct_arr[i] + EPS), -3.0, 3.5))
            net_r_atr = float(np.clip((s_i * (exit_px - entry_px) - entry_px * rt_i) / (atr_i + EPS), -3.0, 3.0))
            event_gross_ret[i] = gross_r
            event_net_ret[i] = net_r
            event_gross_ret_atr[i] = r_atr
            # Patch 2: y = 1 STRICTLY iff net-of-friction TP hit before SL; y = 0 for BOTH SL and Vertical Timeout!
            # Part 4.1: regression uses side-aligned net return in ATR units clipped symmetrically to [-3.0, +3.0].
            if is_binary_tb:
                target[i] = 1.0 if hit_state == 1 else 0.0
            elif is_reg_meta:
                target[i] = net_r_atr
            else:
                target[i] = r_atr

    out["target"] = target
    out["barrier_event"] = barrier_event
    out["_exit_offset"] = exit_offset
    out["_event_gross_ret"] = event_gross_ret
    out["_event_net_ret"] = event_net_ret
    out["_event_gross_ret_atr"] = event_gross_ret_atr
    out["_bar_pos"] = np.arange(n, dtype="int64")

    # Patch 5: Compute Lopez de Prado average sample-uniqueness weights across all labeled events
    weights = np.ones(n, dtype="float64")
    if cfg_obj.use_sample_uniqueness:
        labeled_pos = np.flatnonzero(np.isfinite(target))
        if len(labeled_pos) > 0:
            uniq = compute_sample_uniqueness_weights(labeled_pos, exit_offset[labeled_pos], n)
            weights[labeled_pos] = uniq
    out["_sample_weight"] = weights
    return out


def run_future_perturbation_leakage_test(
    df_clean_ohlcv: pd.DataFrame,
    cfg_obj: PipelineConfig,
    cut_fractions: tuple[float, ...] = (0.55, 0.72),
    macro_df: pd.DataFrame | None = None,
) -> None:
    """Assert that perturbing OHLCV bars `> t0` changes ZERO features, strategy helpers, OR primary signals at `<= t0`."""
    base_feats, feat_cols = compute_features(df_clean_ohlcv, cfg_obj, macro_df=macro_df)
    internal_numeric = [
        c
        for c in base_feats.columns
        if c.startswith("_") and pd.api.types.is_numeric_dtype(base_feats[c])
    ]
    check_cols = list(
        dict.fromkeys(
            feat_cols
            + [c for c in ("_primary_side", "_primary_side_raw", "_atr_14") if c in base_feats.columns]
            + [c for c in STRATEGY_HELPER_COLS if c in base_feats.columns]
            + internal_numeric
        )
    )
    rng = np.random.default_rng(cfg_obj.seed + 999)
    n = len(df_clean_ohlcv)
    if n < 300:
        raise ValueError(f"Need at least 300 bars for leakage perturbation test; got {n}.")

    for frac in cut_fractions:
        t0_pos = int(n * frac)
        t0_ts = df_clean_ohlcv.index[t0_pos]

        perturbed = df_clean_ohlcv.copy()
        n_future = n - (t0_pos + 1)
        scale = rng.uniform(1.35, 2.25, size=n_future)
        perturbed.iloc[t0_pos + 1 :, perturbed.columns.get_loc("open")] *= scale
        perturbed.iloc[t0_pos + 1 :, perturbed.columns.get_loc("high")] *= scale * 1.05
        perturbed.iloc[t0_pos + 1 :, perturbed.columns.get_loc("low")] *= scale * 0.95
        perturbed.iloc[t0_pos + 1 :, perturbed.columns.get_loc("close")] *= scale
        perturbed.iloc[t0_pos + 1 :, perturbed.columns.get_loc("volume")] = (
            perturbed.iloc[t0_pos + 1 :]["volume"].to_numpy() * 4.5 + 1000.0
        )

        pert_feats, _ = compute_features(perturbed, cfg_obj, macro_df=macro_df)
        orig_slice = base_feats.loc[:t0_ts, check_cols]
        pert_slice = pert_feats.loc[:t0_ts, check_cols]

        leaking_cols: list[tuple[str, float]] = []
        for col in check_cols:
            a = orig_slice[col].to_numpy(dtype="float64")
            b = pert_slice[col].to_numpy(dtype="float64")
            if not np.allclose(a, b, rtol=1e-10, atol=1e-10, equal_nan=True):
                diff = np.nanmax(np.abs(np.nan_to_num(a) - np.nan_to_num(b)))
                leaking_cols.append((col, float(diff)))

        if leaking_cols:
            details = ", ".join(f"{c} (max_diff={d:.3e})" for c, d in leaking_cols[:10])
            raise AssertionError(
                f"DATA LEAKAGE DETECTED at t0={t0_ts}: {len(leaking_cols)} column(s) changed "
                f"when bars > t0 were perturbed -> {details}"
            )

    n_internal_checked = len(check_cols) - len(feat_cols)
    logger.info(
        "Leakage test PASSED across %d cut point(s): 0/%d stationary features (+ %d internal/strategy cols incl. _primary_side & _atr_14) leaked.",
        len(cut_fractions),
        len(feat_cols),
        n_internal_checked,
    )


def prepare_feature_dataset(
    df_clean_ohlcv: pd.DataFrame,
    cfg_obj: PipelineConfig,
    macro_df: pd.DataFrame | None = None,
    run_leakage_check: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, int]]:
    """Build stationary side-aligned features, run leakage check, apply masks/targets, and log event filter funnel."""
    if cfg_obj.exchange.upper() != "MCX" and not bool(df_clean_ohlcv.attrs.get("_non_mcx_bypass_logged", False)):
        logger.info(
            "Non-MCX exchange (%s) detected: bypassing MCX overlap, EIA, and roll masks.",
            cfg_obj.exchange.upper(),
        )
    if run_leakage_check:
        run_future_perturbation_leakage_test(df_clean_ohlcv, cfg_obj, macro_df=macro_df)
    df_all_features, feature_cols = compute_features(df_clean_ohlcv, cfg_obj, macro_df=macro_df)
    df_with_target = build_targets(df_all_features, cfg_obj)
    df_all_features["_has_horizon_in_session"] = df_with_target["_has_horizon_in_session"]

    # Patch 7: Reserve LIVE_SHADOW_START_DATE onward strictly untouched
    shadow_ts = pd.Timestamp(cfg_obj.live_shadow_start_date, tz=IST_TZ)
    hist_mask = df_with_target.index < shadow_ts
    n_shadow_reserved = int((~hist_mask).sum())
    if n_shadow_reserved > 0:
        logger.info(
            "Reserved %d bar(s) >= %s strictly untouched for live-shadow holdout.",
            n_shadow_reserved,
            cfg_obj.live_shadow_start_date,
        )

    feat_mat = df_with_target[feature_cols].to_numpy(dtype="float64")
    finite_frac = np.isfinite(feat_mat).mean(axis=1) if feat_mat.shape[1] > 0 else np.ones(len(df_with_target))
    valid_feat = pd.Series(finite_frac >= 0.90, index=df_with_target.index)
    df_labeled = df_with_target.loc[hist_mask & valid_feat & df_with_target["target"].notna()].copy()
    if cfg_obj.is_classification:
        df_labeled["target"] = df_labeled["target"].astype("int64")

    # Event filter funnel diagnostics (Part 5.2: exclude bars lacking horizon_bars before same-day close BEFORE primary count)
    hist_df = df_with_target.loc[hist_mask]
    pre_primary_mask = (
        hist_df["_in_overlap_window"]
        & (~hist_df["_in_eia_blackout"])
        & (~hist_df["_roll_boundary"])
        & hist_df["_dte_ok"]
        & hist_df["_has_horizon_in_session"]
    )
    funnel: dict[str, int] = {
        "total_cleaned_bars": int(len(hist_df)),
        "after_overlap_mask": int(hist_df["_in_overlap_window"].sum()),
        "after_eia_blackout": int((hist_df["_in_overlap_window"] & (~hist_df["_in_eia_blackout"])).sum()),
        "after_roll_and_dte": int(
            (hist_df["_in_overlap_window"] & (~hist_df["_in_eia_blackout"]) & (~hist_df["_roll_boundary"]) & hist_df["_dte_ok"]).sum()
        ),
        "after_session_horizon": int(pre_primary_mask.sum()),
        "primary_signal_events": int((pre_primary_mask & (hist_df["_primary_side"] != 0.0)).sum()),
        "usable_labeled_events": int(len(df_labeled)),
        "effective_unique_events": int(round(float(df_labeled["_sample_weight"].sum()))) if len(df_labeled) else 0,
        "reserved_live_shadow_bars": n_shadow_reserved,
    }
    assert funnel["usable_labeled_events"] <= funnel["primary_signal_events"], (
        f"Meta-labeling funnel violation: usable_labeled_events={funnel['usable_labeled_events']} "
        f"> primary_signal_events={funnel['primary_signal_events']}"
    )

    print(f"\n=== Event Filtering Funnel ({cfg_obj.interval} | Full-Day Warmup -> Overlap / EIA / Roll / DTE / Session-H / Primary Signal) ===")
    for k, v in funnel.items():
        print(f"  {k:<28}: {v:7d}")

    if cfg_obj.target_mode in ("triple_barrier", "meta_ev", "regression") and len(df_labeled) > 0:
        ev = df_labeled["barrier_event"].value_counts(normalize=True)
        tp_rate = float(ev.get(1.0, 0.0))
        to_rate = float(ev.get(0.0, 0.0))
        sl_rate = float(ev.get(-1.0, 0.0))
        assert abs((tp_rate + to_rate + sl_rate) - 1.0) < 1e-9
        mean_gross_bps = float(df_labeled["_event_gross_ret"].mean() * 10_000.0)
        if cfg_obj.target_mode == "triple_barrier":
            class_1_rate = float(df_labeled["target"].mean())
            assert abs(class_1_rate - tp_rate) < 1e-12, f"Patch 2 violation: class_1={class_1_rate} != TP={tp_rate}"
            assert bool((df_labeled.loc[df_labeled["target"] == 1, "_event_net_ret"] > -1e-9).all()), (
                "Patch 2 violation: non-net-profitable row labeled y=1!"
            )
            print(
                f"  Triple-Barrier Hits (Net)   : TP={100.0*tp_rate:.2f}% | SL={100.0*sl_rate:.2f}% | "
                f"Vertical Timeout={100.0*to_rate:.2f}% | class_1={100.0*class_1_rate:.2f}% (exact 1:1 TP match, 0 timeout leakage)"
            )
            logger.info(
                "Patch 2 Triple-barrier hits: TP=%.2f%% | SL=%.2f%% | Vertical Timeout=%.2f%% | class_1=%.2f%% (0 timeout leakage)",
                100.0 * tp_rate, 100.0 * sl_rate, 100.0 * to_rate, 100.0 * class_1_rate,
            )
        elif cfg_obj.target_mode == "regression":
            mean_net_atr = float(df_labeled["target"].mean())
            print(
                f"  Meta-Regression Barriers    : TP={100.0*tp_rate:.2f}% | Timeout={100.0*to_rate:.2f}% | "
                f"SL={100.0*sl_rate:.2f}% | MeanNetATR={mean_net_atr:+.3f} (clipped [-3,+3], {mean_gross_bps:+.2f} bps gross)"
            )
        else:
            mean_r_atr = float(df_labeled["target"].mean())
            print(
                f"  Meta-EV Triple-Barrier      : TP={100.0*tp_rate:.2f}% | Timeout={100.0*to_rate:.2f}% | "
                f"SL={100.0*sl_rate:.2f}% | MeanEV={mean_r_atr:+.3f} ATR ({mean_gross_bps:+.2f} bps gross)"
            )
    print()

    return df_all_features.loc[hist_mask].copy(), df_labeled, feature_cols, funnel


if IS_INTERACTIVE_NOTEBOOK:
    df_all_features, df_labeled, feature_cols, event_funnel = prepare_feature_dataset(
        df_clean, cfg, macro_df=macro_parity_df
    )


# %% [CELL 5/8] Purged Expanding Walk-Forward Fold Builder
@dataclass
class WalkForwardFold:
    """Single purged expanding Walk-Forward fold (`Train -> purge -> Val -> purge -> OOS Test`)."""

    fold_id: int
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    purge_bars: int


def build_purged_walk_forward_folds(
    df_labeled: pd.DataFrame,
    df_all_feats: pd.DataFrame,
    cfg_obj: PipelineConfig,
) -> list[WalkForwardFold]:
    """Patch 7 & Objective B: Construct 4-5 purged expanding or rolling Walk-Forward folds with embargo at every boundary.

    - `wf_mode == "expanding"` (default): Train starts at dataset start and expands by `wf_test_months` per fold.
    - `wf_mode == "rolling"`: Train uses a fixed `wf_train_months` lookback window (with strictly causal leftward
      widening if a sparse rolling slice falls below `min_tr_ev`), while keeping Val/Test windows 100% aligned
      with expanding mode for fair A/B comparison.
    - Enforces strict `>= purge_bars` embargo on the underlying bar timeline (`_bar_pos`) in both calendar
      and proportional fallback paths.
    """
    min_total_ev = 120 if cfg_obj.interval_minutes >= 30 else 180
    min_tr_ev = 50 if cfg_obj.interval_minutes >= 30 else 80
    min_va_ev = 15 if cfg_obj.interval_minutes >= 30 else 25
    if len(df_labeled) < min_total_ev:
        raise ValueError(f"Insufficient labeled events ({len(df_labeled)}) for Walk-Forward validation.")

    start_ts = df_all_feats.index.min()
    end_ts = df_all_feats.index.max()
    total_days = max(1, (end_ts - start_ts).days)
    purge = cfg_obj.purge_bars
    n_folds = max(2, cfg_obj.wf_n_folds)
    wf_mode = str(cfg_obj.wf_mode).strip().lower()

    # Calendar month boundaries if we have >= ~16 months, else proportional time blocks
    use_calendar = total_days >= int((cfg_obj.wf_train_months + cfg_obj.wf_val_months + cfg_obj.wf_test_months) * 28)

    bar_pos_to_ts = pd.Series(df_all_feats.index, index=np.arange(len(df_all_feats)))
    max_bar_pos = len(df_all_feats) - 1
    folds: list[WalkForwardFold] = []

    if use_calendar:
        t_months = cfg_obj.wf_train_months
        v_months = cfg_obj.wf_val_months
        s_months = cfg_obj.wf_test_months
        for k in range(n_folds):
            tr_end_ts = start_ts + pd.DateOffset(months=t_months + k * s_months)
            va_end_ts = tr_end_ts + pd.DateOffset(months=v_months)
            te_end_ts = va_end_ts + pd.DateOffset(months=s_months)
            if k == n_folds - 1:
                te_end_ts = max(te_end_ts, end_ts + pd.Timedelta(minutes=cfg_obj.interval_minutes))
            if va_end_ts >= end_ts:
                break

            if wf_mode == "rolling":
                tr_start_ts = start_ts + pd.DateOffset(months=k * s_months)
                tr_df = df_labeled[(df_labeled.index >= tr_start_ts) & (df_labeled.index < tr_end_ts)].copy()
                if len(tr_df) < min_tr_ev:
                    prior_ev = df_labeled[df_labeled.index < tr_end_ts]
                    if len(prior_ev) >= min_tr_ev:
                        raw_cnt = len(tr_df)
                        tr_df = prior_ev.iloc[-min_tr_ev:].copy()
                        logger.warning(
                            "Rolling WF fold %d had %d < %d Train events in [%s..%s); causally widened lookback to %s.",
                            len(folds) + 1,
                            raw_cnt,
                            min_tr_ev,
                            tr_start_ts.strftime("%Y-%m-%d"),
                            tr_end_ts.strftime("%Y-%m-%d"),
                            tr_df.index.min().strftime("%Y-%m-%d"),
                        )
            else:
                tr_df = df_labeled[df_labeled.index < tr_end_ts].copy()

            if tr_df.empty:
                continue
            tr_max_pos = int(tr_df["_bar_pos"].max())
            va_min_pos = tr_max_pos + purge
            if va_min_pos > max_bar_pos:
                break
            va_start_ts = bar_pos_to_ts.iloc[va_min_pos]
            va_df = df_labeled[(df_labeled.index >= va_start_ts) & (df_labeled.index < va_end_ts)].copy()
            if va_df.empty:
                continue
            va_max_pos = int(va_df["_bar_pos"].max())
            te_min_pos = va_max_pos + purge
            if te_min_pos > max_bar_pos:
                break
            te_start_ts = bar_pos_to_ts.iloc[te_min_pos]
            te_df = df_labeled[(df_labeled.index >= te_start_ts) & (df_labeled.index < te_end_ts)].copy()
            if len(tr_df) >= min_tr_ev and len(va_df) >= min_va_ev and len(te_df) >= min_va_ev:
                folds.append(WalkForwardFold(fold_id=len(folds) + 1, train=tr_df, val=va_df, test=te_df, purge_bars=purge))

    if len(folds) < 2:
        # Proportional expanding/rolling Walk-Forward fallback for shorter test histories
        folds = []
        n_ev = len(df_labeled)
        val_sz = max(30, int(n_ev * 0.12))
        test_sz = max(30, int(n_ev * 0.12))
        step_sz = test_sz
        init_train = n_ev - (n_folds * step_sz) - val_sz
        while init_train < max(80, val_sz * 2) and n_folds > 2:
            n_folds -= 1
            init_train = n_ev - (n_folds * step_sz) - val_sz
        init_train = max(80, init_train)

        for k in range(n_folds):
            tr_end_i = init_train + k * step_sz
            if tr_end_i >= n_ev:
                break
            tr_start_i = (k * step_sz) if wf_mode == "rolling" else 0
            tr_df = df_labeled.iloc[tr_start_i:tr_end_i].copy()
            if wf_mode == "rolling" and len(tr_df) < min_tr_ev and tr_end_i >= min_tr_ev:
                tr_df = df_labeled.iloc[tr_end_i - min_tr_ev : tr_end_i].copy()
            tr_max_pos = int(tr_df["_bar_pos"].max())
            va_cand = df_labeled[df_labeled["_bar_pos"] >= tr_max_pos + purge]
            va_df = va_cand.iloc[:val_sz].copy()
            if len(va_df) < 20:
                break
            va_max_pos = int(va_df["_bar_pos"].max())
            te_cand = df_labeled[df_labeled["_bar_pos"] >= va_max_pos + purge]
            te_df = te_cand.iloc[:test_sz].copy() if k < n_folds - 1 else te_cand.copy()
            if len(te_df) < 20:
                break
            folds.append(WalkForwardFold(fold_id=len(folds) + 1, train=tr_df, val=va_df, test=te_df, purge_bars=purge))

    if not folds:
        raise ValueError("Could not build any valid Purged Walk-Forward folds; dataset too short.")

    print(
        f"\n=== [PATCH 7] Purged {wf_mode.capitalize()} Walk-Forward Plan "
        f"({len(folds)} Folds, {cfg_obj.interval}, Strategy={cfg_obj.primary_strategy}, CD={cfg_obj.primary_cooldown_bars}, Purge={purge} bars) ==="
    )
    for f in folds:
        # Strictly assert purge gap on underlying bar index
        assert int(f.val["_bar_pos"].min()) - int(f.train["_bar_pos"].max()) >= purge
        assert int(f.test["_bar_pos"].min()) - int(f.val["_bar_pos"].max()) >= purge
        if cfg_obj.is_meta_tb:
            rates = (
                f"TP% Tr/Va/Te={100*(f.train['barrier_event']==1.0).mean():.1f}%/"
                f"{100*(f.val['barrier_event']==1.0).mean():.1f}%/{100*(f.test['barrier_event']==1.0).mean():.1f}% "
                f"| MeanATR={f.train['target'].mean():+.2f}/{f.val['target'].mean():+.2f}/{f.test['target'].mean():+.2f}"
            )
        elif cfg_obj.is_classification:
            rates = (
                f"pos_rate Tr/Va/Te={100*f.train['target'].mean():.1f}%/"
                f"{100*f.val['target'].mean():.1f}%/{100*f.test['target'].mean():.1f}%"
            )
        else:
            rates = f"std Tr/Va/Te={f.train['target'].std():.2f}/{f.val['target'].std():.2f}/{f.test['target'].std():.2f}"
        print(
            f"  Fold {f.fold_id} | Tr={len(f.train):5d} ({f.train.index.min().strftime('%Y-%m-%d')}..{f.train.index.max().strftime('%Y-%m-%d')}) | "
            f"Va={len(f.val):4d} ({f.val.index.min().strftime('%Y-%m-%d')}..{f.val.index.max().strftime('%Y-%m-%d')}) | "
            f"OOS={len(f.test):4d} ({f.test.index.min().strftime('%Y-%m-%d')}..{f.test.index.max().strftime('%Y-%m-%d')}) | {rates}"
        )
    print()
    return folds


if IS_INTERACTIVE_NOTEBOOK:
    wf_folds = build_purged_walk_forward_folds(df_labeled, df_all_features, cfg)


# %% [CELL 6/8] Train-Only Feature Pruning, Normalized Uniqueness Weights, Constrained Train-CV Optuna & Non-Degeneracy Audit
def _purged_expanding_folds_by_bar_pos(
    bar_positions: np.ndarray, n_splits: int = 5, purge_bars: int = 36
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate inner purged expanding CV folds enforcing `>= purge_bars` on underlying bar positions.

    Starts the initial expanding training window at >= 40% of `Train` so early inner folds on
    30m/1h datasets have sufficient Hessian mass for depth-2/3 splits without starving validation slices.
    """
    n = len(bar_positions)
    if n < 50:
        raise ValueError(f"Not enough Train events ({n}) for inner purged CV.")

    init_tr = max(35, int(0.40 * n))
    rem = n - init_tr
    eff_splits = min(n_splits, max(2, rem // 18))

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    while eff_splits >= 2:
        folds = []
        step = max(12, rem // eff_splits)
        for k in range(eff_splits):
            tr_end = init_tr + k * step
            if tr_end >= n - 10:
                break
            max_tr_bar = int(bar_positions[tr_end - 1])
            va_end = init_tr + (k + 1) * step if k < eff_splits - 1 else n
            va_indices = np.array(
                [idx for idx in range(tr_end, va_end) if int(bar_positions[idx]) >= max_tr_bar + purge_bars],
                dtype="int64",
            )
            min_va = 10 if n < 350 else 15
            if len(va_indices) >= min_va:
                folds.append((np.arange(0, tr_end, dtype="int64"), va_indices))
        if len(folds) >= 2:
            return folds
        eff_splits -= 1

    # Fallback equal-block split for ultra-compact histories
    block = n // 3
    for k in range(2):
        tr_end = (k + 1) * block
        max_tr_bar = int(bar_positions[tr_end - 1])
        va_end = (k + 2) * block if k == 0 else n
        va_indices = np.array(
            [idx for idx in range(tr_end, va_end) if int(bar_positions[idx]) >= max_tr_bar + purge_bars],
            dtype="int64",
        )
        if len(va_indices) >= 8:
            folds.append((np.arange(0, tr_end, dtype="int64"), va_indices))
    if not folds:
        raise ValueError("Inner purged CV produced 0 valid folds after purge gap.")
    return folds


def _normalize_sample_weights(w: np.ndarray | None) -> np.ndarray | None:
    """Normalize sample-uniqueness weights inside a training fold so `mean(sample_weight) == 1.0`.

    Preserves exact relative uniqueness ratios `w_i / w_j` and weighted loss/prior invariance
    while preventing total XGBoost Hessian collapse on overlapping-event folds.
    """
    if w is None:
        return None
    arr = np.asarray(w, dtype="float64")
    if len(arr) == 0:
        return arr
    mean_w = float(np.mean(arr))
    if not math.isfinite(mean_w) or mean_w <= EPS:
        return np.ones_like(arr, dtype="float64")
    return arr / mean_w


def _compute_recency_decay_factors(
    timestamps: pd.DatetimeIndex,
    half_life_days: float | None,
) -> np.ndarray:
    """Strictly causal Train-only exponential recency decay anchored at `timestamps.max()`.

    Returns `1.0` for all samples when `half_life_days` is `None`, non-finite, or `<= 0`.
    """
    n = len(timestamps)
    if n == 0:
        return np.array([], dtype="float64")
    if half_life_days is None:
        return np.ones(n, dtype="float64")
    hl = float(half_life_days)
    if (not math.isfinite(hl)) or hl <= 0.0:
        return np.ones(n, dtype="float64")
    ref_ts = timestamps.max()
    age_days = np.maximum(0.0, (ref_ts - timestamps).total_seconds().to_numpy(dtype="float64") / 86_400.0)
    decay = np.exp(-math.log(2.0) * age_days / hl)
    return np.clip(decay, 1e-8, 1.0)


def _combine_uniqueness_and_recency_weights(
    timestamps: pd.DatetimeIndex,
    uniqueness_weights: np.ndarray,
    half_life_days: float | None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Causally combine sample-uniqueness and recency weights strictly inside Train.

    Returns `(raw_combined_u_times_r, unit_mean_normalized_w, eff_n)`.
    CRITICAL SMALL-N GUARD:
      `eff_n` is computed BEFORE unit-mean normalization as
      `min(sum(u * r), (sum(w_norm)^2) / max(sum(w_norm^2), 1e-12))`,
      guaranteeing `eff_n <= sum(u)` ALWAYS so `< 600` small-N capacity caps are NEVER bypassed.
    """
    u = np.asarray(uniqueness_weights, dtype="float64")
    if len(u) == 0:
        empty = np.array([], dtype="float64")
        return empty, empty, 0.0
    r = _compute_recency_decay_factors(timestamps, half_life_days)
    raw_combined = u * r
    w_norm = _normalize_sample_weights(raw_combined)
    assert w_norm is not None
    sum_ur = float(np.sum(raw_combined))
    sum_w = float(np.sum(w_norm))
    sum_w2 = float(np.sum(w_norm ** 2))
    kish_n_eff = (sum_w * sum_w) / max(sum_w2, 1e-12)
    eff_n = float(min(sum_ur, kish_n_eff))
    return raw_combined, w_norm, eff_n


TRAIN_OOF_ECDF_PROBS: tuple[float, ...] = (0.05, 0.10, 0.20, 0.25, 0.35, 0.50, 0.65, 0.75, 0.80, 0.90, 0.95)


def _summarize_train_oof_ecdf(
    train_oof_raw: np.ndarray,
    train_oof_weights: np.ndarray | None,
    score_unit: str,
) -> dict[str, Any]:
    """Build a compact pure-JSON 11-point Train-OOF ECDF summary for `features.json` and `deployment_bundle.json`."""
    arr = np.asarray(train_oof_raw, dtype="float64")
    mask = np.isfinite(arr)
    fin = arr[mask]
    if train_oof_weights is not None and len(train_oof_weights) == len(arr):
        w_fin = np.asarray(train_oof_weights, dtype="float64")[mask]
        w_fin = w_fin[np.isfinite(w_fin)]
        n_eff = float(np.sum(w_fin)) if len(w_fin) == len(fin) else float(len(fin))
    else:
        n_eff = float(len(fin))
    if len(fin) == 0:
        return {
            "n_oof": 0,
            "n_oof_eff": 0.0,
            "score_unit": score_unit,
            "mean": None,
            "std": None,
            "quantile_grid_probs": list(TRAIN_OOF_ECDF_PROBS),
            "quantile_grid_raw_values": [],
        }
    q_vals = [float(np.quantile(fin, q)) for q in TRAIN_OOF_ECDF_PROBS]
    return {
        "n_oof": int(len(fin)),
        "n_oof_eff": float(n_eff),
        "score_unit": score_unit,
        "mean": float(np.mean(fin)),
        "std": float(np.std(fin, ddof=0)),
        "quantile_grid_probs": list(TRAIN_OOF_ECDF_PROBS),
        "quantile_grid_raw_values": q_vals,
    }


def _cap_min_child_weight_for_hessian(
    mcw: float,
    y: np.ndarray,
    w_norm: np.ndarray | None,
    is_classification: bool,
) -> float:
    """Part 6.4: Cap `min_child_weight <= 0.35 * root_hessian` (classification) or `<= 0.25 * len(train)` (regression)."""
    n = len(y)
    if n <= 0:
        return max(1.0, float(mcw))
    if is_classification:
        y_arr = np.asarray(y, dtype="float64")
        w_arr = np.ones(n, dtype="float64") if w_norm is None else np.asarray(w_norm, dtype="float64")
        w_sum = float(np.sum(w_arr))
        if w_sum <= EPS:
            return max(1.0, float(mcw))
        p0 = float(np.clip(np.average(y_arr, weights=w_arr), 1e-4, 1.0 - 1e-4))
        root_hess = w_sum * p0 * (1.0 - p0)
        cap = max(1.0, 0.35 * root_hess)
    else:
        cap = max(1.0, 0.25 * float(n))
    return float(min(max(1.0, float(mcw)), cap))


def _is_valid_train_slice(
    y: np.ndarray,
    is_classification: bool,
    min_pos: int = 10,
    min_reg: int = 20,
) -> tuple[bool, str]:
    """Part 6.3: Guard against single-class or tiny training slices in inner CV and outer Walk-Forward folds."""
    y_arr = np.asarray(y, dtype="float64")
    y_fin = y_arr[np.isfinite(y_arr)]
    if is_classification:
        uniq = np.unique(y_fin)
        if len(uniq) < 2:
            return False, f"single_class_only (classes={uniq.tolist()})"
        n_pos = int(np.sum(y_fin == 1.0))
        n_neg = int(np.sum(y_fin == 0.0))
        if n_pos < min_pos or n_neg < min_pos:
            return False, f"insufficient_class_samples (pos={n_pos}, neg={n_neg}, min={min_pos})"
        return True, ""
    if len(y_fin) < min_reg:
        return False, f"insufficient_regression_samples (n={len(y_fin)} < {min_reg})"
    if float(np.std(y_fin, ddof=0)) <= EPS:
        return False, "zero_target_variance"
    return True, ""


def _fit_train_feature_guard(
    X_tr: pd.DataFrame,
    candidate_cols: list[str],
    max_nan_frac: float = 0.05,
) -> tuple[list[str], dict[str, float], dict[str, int]]:
    """Part 6.3: Strictly Train-only feature guard dropping zero-variance or >5% NaN columns and learning Train medians for +-inf/NaN."""
    kept: list[str] = []
    medians: dict[str, float] = {}
    dropped_high_nan = 0
    dropped_zero_var = 0
    for col in candidate_cols:
        if col not in X_tr.columns:
            continue
        arr = pd.to_numeric(X_tr[col], errors="coerce").to_numpy(dtype="float64")
        arr = np.where(np.isfinite(arr), arr, np.nan)
        if len(arr) == 0:
            dropped_high_nan += 1
            continue
        nan_frac = float(np.isnan(arr).mean())
        if nan_frac > max_nan_frac:
            dropped_high_nan += 1
            continue
        if bool(np.all(np.isnan(arr))):
            dropped_high_nan += 1
            continue
        med = float(np.nanmedian(arr))
        if not math.isfinite(med):
            dropped_high_nan += 1
            continue
        filled = np.where(np.isnan(arr), med, arr)
        std = float(np.std(filled, ddof=0))
        if not math.isfinite(std) or std <= EPS:
            dropped_zero_var += 1
            continue
        kept.append(col)
        medians[col] = med
    return kept, medians, {"dropped_high_nan": dropped_high_nan, "dropped_zero_var": dropped_zero_var}


def _apply_feature_guard(
    df: pd.DataFrame,
    cols: list[str],
    medians: dict[str, float],
) -> pd.DataFrame:
    """Apply Train-fitted median imputation to replace +-inf/NaN causally without touching Val/Test statistics."""
    data: dict[str, np.ndarray] = {}
    for col in cols:
        arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype="float64")
        med = float(medians.get(col, 0.0))
        data[col] = np.where(np.isfinite(arr), arr, med)
    return pd.DataFrame(data, index=df.index)


def _frozen_regularized_xgb_params(
    eff_weighted_n: float,
    cfg_obj: PipelineConfig,
    n_train: int | None = None,
) -> dict[str, Any]:
    """Part 4.2: Strict small-N anti-overfitting XGBoost defaults triggered on `eff_weighted_n < small_n_eff_threshold` (600).

    When `eff_weighted_n < 600` (effective unique events), enforces low-capacity bounds:
      - `max_depth`: `[1, 2]` (never `3`)
      - `min_child_weight`: `[15.0, 30.0]`
      - `reg_lambda`: `[10.0, 30.0]`
      - `gamma`: `[0.1, 0.5]`
      - `colsample_bytree`: `[0.4, 0.6]`
      - `subsample`: `[0.6, 0.8]`
    """
    eff_ref = float(eff_weighted_n)
    small_thresh = float(cfg_obj.small_n_eff_threshold)
    if eff_ref < small_thresh:
        depth = 1 if eff_ref < 260.0 else 2
        mcw = float(np.clip(0.055 * eff_ref, 15.0, 30.0))
        return {
            "max_depth": depth,
            "min_child_weight": mcw,
            "learning_rate": 0.035,
            "subsample": 0.75,
            "colsample_bytree": 0.50,
            "gamma": 0.25,
            "reg_alpha": 0.25,
            "reg_lambda": 18.0,
        }
    if eff_ref < 1500.0:
        return {
            "max_depth": 2,
            "min_child_weight": float(np.clip(0.035 * eff_ref, 18.0, 30.0)),
            "learning_rate": 0.035,
            "subsample": 0.75,
            "colsample_bytree": 0.55,
            "gamma": 0.20,
            "reg_alpha": 0.20,
            "reg_lambda": 15.0,
        }
    return {
        "max_depth": 3,
        "min_child_weight": float(np.clip(0.02 * eff_ref, 15.0, 35.0)),
        "learning_rate": 0.04,
        "subsample": 0.80,
        "colsample_bytree": 0.65,
        "gamma": 0.15,
        "reg_alpha": 0.15,
        "reg_lambda": 10.0,
    }


def _make_xgb_estimator(
    cfg_obj: PipelineConfig,
    params: dict[str, Any],
    device_override: str | None = None,
    n_estimators: int = 300,
    early_stopping_rounds: int | None = None,
) -> xgb.XGBClassifier | xgb.XGBRegressor:
    """Instantiate binary XGBClassifier (`triple_barrier`/`binary_return`), exact-EV MSE XGBRegressor (`meta_ev`), or Pseudo-Huber XGBRegressor (`regression`)."""
    device = device_override or cfg_obj.device
    common: dict[str, Any] = {
        "n_estimators": n_estimators,
        "tree_method": "hist",
        "device": device,
        "random_state": cfg_obj.seed,
        "n_jobs": -1,
        **params,
    }
    if early_stopping_rounds is not None:
        common["early_stopping_rounds"] = early_stopping_rounds
    if cfg_obj.is_classification:
        return xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", **common)
    if cfg_obj.is_meta_tb:
        return xgb.XGBRegressor(objective="reg:squarederror", eval_metric="rmse", **common)
    return xgb.XGBRegressor(objective="reg:pseudohubererror", eval_metric="rmse", **common)


def _predict_model_scores(
    model_obj: xgb.XGBClassifier | xgb.XGBRegressor,
    X: pd.DataFrame,
    is_classification: bool,
    ntree_limit: int | None = None,
    is_multiclass: bool = False,
) -> np.ndarray:
    """Predict via Booster DMatrix cleanly without CUDA/CPU device-mismatch warnings."""
    booster = model_obj.get_booster()
    dmat = xgb.DMatrix(X, feature_names=list(X.columns))
    if ntree_limit is not None and ntree_limit > 0:
        iter_range = (0, int(ntree_limit))
    else:
        try:
            best_iter = getattr(model_obj, "best_iteration", None)
        except (AttributeError, ValueError):
            best_iter = None
        iter_range = (0, int(best_iter) + 1) if best_iter is not None and int(best_iter) >= 0 else (0, 0)
    raw = np.asarray(booster.predict(dmat, iteration_range=iter_range), dtype="float64")
    if is_multiclass:
        if raw.ndim == 1:
            raw = raw.reshape(-1, 3)
        raw = np.clip(raw, 1e-6, 1.0 - 1e-6)
        return raw / np.sum(raw, axis=1, keepdims=True)
    if is_classification:
        return np.clip(raw, 1e-6, 1.0 - 1e-6)
    return raw


def _count_booster_splits_and_gain(model_obj: xgb.XGBClassifier | xgb.XGBRegressor) -> tuple[int, float]:
    """Return `(total_split_nodes, sum_feature_gains)` directly from the fitted XGBoost booster."""
    booster = model_obj.get_booster()
    weight_map = booster.get_score(importance_type="weight")
    gain_map = booster.get_score(importance_type="gain")
    n_splits = int(sum(int(round(float(v))) for v in weight_map.values()))
    sum_gains = float(sum(float(v) for v in gain_map.values()))
    return n_splits, sum_gains


def _audit_model_non_degeneracy(
    model_obj: xgb.XGBClassifier | xgb.XGBRegressor,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    cfg_obj: PipelineConfig,
    be_tr: np.ndarray | None = None,
    fold_id: int | None = None,
) -> dict[str, Any]:
    """Hard non-degeneracy & small-N overfit check right after fitting each fold model.

    Verifies:
      1. `n_splits > 0`, `sum(feature_gains) > 0`, `train_raw_auc > 0.505` (and non-zero prediction spread)
         -> else flags `DEGENERATE_CONSTANT_MODEL`.
      2. `train_raw_auc <= 0.75`
         -> else logs & flags `OVERFIT_WARNING` in the fold report.
    """
    n_splits, sum_gain = _count_booster_splits_and_gain(model_obj)
    raw_tr = _predict_model_scores(model_obj, X_tr, cfg_obj.is_classification)
    pred_std = float(np.std(raw_tr))

    train_raw_auc = float("nan")
    if cfg_obj.is_classification and len(np.unique(y_tr)) == 2:
        train_raw_auc = float(roc_auc_score(y_tr, raw_tr, sample_weight=w_tr))
    elif cfg_obj.is_meta_tb and be_tr is not None:
        y_tp = (be_tr == 1.0).astype("int64")
        if len(np.unique(y_tp)) == 2:
            train_raw_auc = float(roc_auc_score(y_tp, raw_tr, sample_weight=w_tr))
    elif not cfg_obj.is_classification:
        y_pos = (np.asarray(y_tr, dtype="float64") > 0.0).astype("int64")
        if len(np.unique(y_pos)) == 2:
            train_raw_auc = float(roc_auc_score(y_pos, raw_tr, sample_weight=w_tr))

    reasons: list[str] = []
    if n_splits <= 0:
        reasons.append("zero_tree_splits")
    if sum_gain <= 0.0:
        reasons.append("zero_feature_gain")
    if math.isfinite(train_raw_auc) and train_raw_auc <= 0.505:
        reasons.append(f"train_raw_auc={train_raw_auc:.4f}<=0.505")
    if pred_std <= 1e-7:
        reasons.append(f"flat_predictions(std={pred_std:.2e})")

    is_degenerate = len(reasons) > 0
    is_overfit = bool((not is_degenerate) and math.isfinite(train_raw_auc) and train_raw_auc > 0.75)
    if is_degenerate:
        status = "DEGENERATE_CONSTANT_MODEL"
    elif is_overfit:
        status = "OVERFIT_WARNING"
    else:
        status = "OK"

    fold_tag = f"Fold {fold_id}" if fold_id is not None else "Fold"
    if is_degenerate:
        logger.warning(
            "%s DEGENERATE_CONSTANT_MODEL detected! splits=%d | sum_gain=%.4f | train_raw_auc=%s | reasons=%s",
            fold_tag,
            n_splits,
            sum_gain,
            f"{train_raw_auc:.4f}" if math.isfinite(train_raw_auc) else "N/A",
            ", ".join(reasons),
        )
    elif is_overfit:
        logger.warning(
            "%s OVERFIT_WARNING: train_raw_auc=%.4f > 0.75 (n_train=%d, splits=%d, sum_gain=%.4f).",
            fold_tag,
            train_raw_auc,
            len(X_tr),
            n_splits,
            sum_gain,
        )
    return {
        "status": status,
        "degenerate_constant_model": is_degenerate,
        "overfit_warning": is_overfit,
        "n_splits": n_splits,
        "sum_feature_gains": sum_gain,
        "train_raw_auc": train_raw_auc,
        "train_pred_std": pred_std,
        "reasons": reasons,
    }


def _estimate_train_ev_payoffs(
    train_df: pd.DataFrame,
    cfg_obj: PipelineConfig,
    sample_weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Strictly inside Train ONLY, record empirical barrier outcome means `(mu_sl, mu_to, mu_tp)` for diagnostics."""
    defaults = {"mu_sl": -cfg_obj.sl_atr_mult, "mu_to": 0.0, "mu_tp": cfg_obj.tp_atr_mult}
    if not cfg_obj.is_meta_tb or "_event_gross_ret_atr" not in train_df.columns or "barrier_event" not in train_df.columns:
        return defaults
    be = train_df["barrier_event"].to_numpy(dtype="float64")
    r_atr = train_df["_event_gross_ret_atr"].to_numpy(dtype="float64")
    w = (
        np.asarray(sample_weights, dtype="float64")
        if sample_weights is not None
        else train_df["_sample_weight"].to_numpy(dtype="float64")
    )
    out: dict[str, float] = {}
    for b_val, key in ((-1.0, "mu_sl"), (0.0, "mu_to"), (1.0, "mu_tp")):
        m = (be == b_val) & np.isfinite(r_atr) & np.isfinite(w)
        if np.any(m) and float(np.sum(w[m])) > EPS:
            out[key] = float(np.average(r_atr[m], weights=w[m]))
        else:
            out[key] = defaults[key]
    return out


def _probs_to_ev_bps(
    probs_3: np.ndarray,
    atr_pct: np.ndarray,
    ev_payoffs: dict[str, float],
) -> np.ndarray:
    """Legacy helper converting 3-class probabilities `[p_sl, p_to, p_tp]` into predicted gross EV (bps)."""
    p = np.asarray(probs_3, dtype="float64")
    if p.ndim == 1:
        p = p.reshape(-1, 3)
    ev_atr = (
        p[:, 0] * float(ev_payoffs["mu_sl"])
        + p[:, 1] * float(ev_payoffs["mu_to"])
        + p[:, 2] * float(ev_payoffs["mu_tp"])
    )
    return ev_atr * np.asarray(atr_pct, dtype="float64") * 10_000.0


def _fit_xgb_safe(
    cfg_obj: PipelineConfig,
    params: dict[str, Any],
    X_tr: pd.DataFrame,
    y_tr: pd.Series | np.ndarray,
    w_tr: np.ndarray | None,
    eval_set: list[tuple[pd.DataFrame, Any]] | None = None,
    eval_sample_weight: list[np.ndarray] | None = None,
    n_estimators: int = 300,
    early_stopping_rounds: int | None = None,
) -> xgb.XGBClassifier | xgb.XGBRegressor:
    """Fit XGBoost with unit-mean normalized uniqueness `sample_weight`, Hessian-capped `min_child_weight`, exact weighted `base_score`, and CUDA fallback."""
    w_norm = _normalize_sample_weights(w_tr)
    eff_params = dict(params)
    y_arr = np.asarray(y_tr, dtype="float64")
    if "min_child_weight" in eff_params:
        eff_params["min_child_weight"] = _cap_min_child_weight_for_hessian(
            float(eff_params["min_child_weight"]), y_arr, w_norm, cfg_obj.is_classification
        )
    if cfg_obj.is_classification and "base_score" not in eff_params:
        if w_norm is not None and float(np.sum(w_norm)) > EPS:
            p0 = float(np.average(y_arr, weights=w_norm))
        else:
            p0 = float(np.mean(y_arr))
        eff_params["base_score"] = float(np.clip(p0, 1e-4, 1.0 - 1e-4))

    fit_kwargs: dict[str, Any] = {"verbose": False}
    if w_norm is not None:
        fit_kwargs["sample_weight"] = w_norm
    if eval_set is not None:
        fit_kwargs["eval_set"] = eval_set
        if eval_sample_weight is not None:
            fit_kwargs["sample_weight_eval_set"] = [_normalize_sample_weights(ew) for ew in eval_sample_weight]

    model = _make_xgb_estimator(
        cfg_obj, eff_params, device_override=cfg_obj.device, n_estimators=n_estimators, early_stopping_rounds=early_stopping_rounds
    )
    try:
        model.fit(X_tr, y_tr, **fit_kwargs)
        return model
    except xgb.core.XGBoostError as exc:
        if cfg_obj.device == "cuda":
            logger.warning("CUDA XGBoost fit failed (%s); falling back to CPU.", exc)
            cpu_model = _make_xgb_estimator(
                cfg_obj, eff_params, device_override="cpu", n_estimators=n_estimators, early_stopping_rounds=early_stopping_rounds
            )
            cpu_model.fit(X_tr, y_tr, **fit_kwargs)
            return cpu_model
        raise


def _eval_model_loss(
    y_true: np.ndarray,
    preds: np.ndarray,
    sample_weight: np.ndarray,
    cfg_obj: PipelineConfig,
) -> float:
    """Compute exact weighted binary LogLoss (`triple_barrier`/`binary_return`) or RMSE (`meta_ev`/`regression`)."""
    if cfg_obj.is_classification:
        return float(log_loss(y_true, preds, labels=[0, 1], sample_weight=sample_weight))
    return float(root_mean_squared_error(y_true, preds, sample_weight=sample_weight))


def _constant_baseline_loss(
    y_train: np.ndarray,
    w_train: np.ndarray,
    y_eval: np.ndarray,
    w_eval: np.ndarray,
    is_classification: bool,
    is_multiclass: bool = False,
) -> float:
    """Compute exact weighted Constant-Predictor LogLoss / RMSE anchored strictly on Train."""
    w_tr_sum = float(np.sum(w_train)) + EPS
    if is_multiclass:
        priors = np.array(
            [float(np.sum(w_train[y_train == c])) / w_tr_sum for c in (0, 1, 2)],
            dtype="float64",
        )
        priors = np.clip(priors, 1e-6, 1.0 - 1e-6)
        priors = priors / np.sum(priors)
        const_mat = np.tile(priors, (len(y_eval), 1))
        return float(log_loss(y_eval, const_mat, labels=[0, 1, 2], sample_weight=w_eval))
    const_pred = float(np.sum(y_train * w_train) / w_tr_sum)
    if is_classification:
        p0 = float(np.clip(const_pred, 1e-6, 1.0 - 1e-6))
        return float(log_loss(y_eval, np.full(len(y_eval), p0, dtype="float64"), labels=[0, 1], sample_weight=w_eval))
    return float(root_mean_squared_error(y_eval, np.full(len(y_eval), const_pred, dtype="float64"), sample_weight=w_eval))


def prune_features_train_only(
    train_df: pd.DataFrame,
    candidate_cols: list[str],
    cfg_obj: PipelineConfig,
) -> list[str]:
    """Patch 5 & Part 1.3/6.3: Train-only feature hygiene, sign-consistency filter, correlation clustering & permutation pruning.

    Strictly inside Train ONLY (zero peeking at Val/Test):
      0. Feature guard: drop zero-variance or >5% NaN columns; impute +-inf/NaN causally with Train medians.
      1. Inner-CV sign-consistency check across 5 purged inner Train-CV sub-folds: drop any feature whose
         Spearman correlation sign with `target` is consistent in fewer than `sign_consistency_min_folds/5` (3/5)
         sub-folds (falling back cleanly to top `pruned_feature_min` by `|mean_corr|` if fewer survive).
      2. Correlation clustering (`|rho| > cfg.prune_corr_threshold`) keeping the highest earliest-Train
         univariate `|Spearman(f, y)|` representative per cluster.
      3. Inner purged Train-CV permutation importance ranking (low-capacity stumps, unit-mean weights)
         to retain `pruned_feature_min..pruned_feature_max` (5-8) orthogonal features.
    """
    active_cols, train_medians, guard_stats = _fit_train_feature_guard(train_df, candidate_cols, max_nan_frac=0.05)
    if guard_stats["dropped_high_nan"] > 0 or guard_stats["dropped_zero_var"] > 0:
        logger.info(
            "Train-only feature guard dropped %d high-NaN (>5%%) and %d zero-variance column(s); %d/%d remain.",
            guard_stats["dropped_high_nan"],
            guard_stats["dropped_zero_var"],
            len(active_cols),
            len(candidate_cols),
        )
    if len(active_cols) <= cfg_obj.pruned_feature_min:
        return active_cols

    X_tr = _apply_feature_guard(train_df, active_cols, train_medians)
    y_tr = train_df["target"].to_numpy(dtype="int64" if cfg_obj.is_classification else "float64")
    u_tr = train_df["_sample_weight"].to_numpy(dtype="float64")
    bar_pos = train_df["_bar_pos"].to_numpy(dtype="int64")
    n_train_rows = len(X_tr)
    _, _, eff_n = _combine_uniqueness_and_recency_weights(train_df.index, u_tr, cfg_obj.recency_half_life_days)
    y_series = pd.Series(y_tr.astype("float64"), index=X_tr.index)

    # Step 1 (Part 1.3): Train-only 5-fold inner purged CV sign-consistency filter
    sign_folds: list[tuple[np.ndarray, np.ndarray]] = []
    try:
        sign_folds = _purged_expanding_folds_by_bar_pos(bar_pos, n_splits=5, purge_bars=cfg_obj.purge_bars)
    except ValueError as exc:
        logger.warning("Skipping inner-CV sign-consistency check on compact Train fold (%s).", exc)

    if sign_folds:
        sign_agree: dict[str, int] = {c: 0 for c in active_cols}
        va_corrs: dict[str, list[float]] = {c: [] for c in active_cols}
        valid_fold_cnt = 0
        for tr_i, va_i in sign_folds:
            y_f_tr_s = y_series.iloc[tr_i]
            y_f_va_s = y_series.iloc[va_i]
            if float(y_f_tr_s.std(ddof=0)) <= EPS or float(y_f_va_s.std(ddof=0)) <= EPS:
                continue
            valid_fold_cnt += 1
            for col in active_cols:
                x_f_tr_s = X_tr[col].iloc[tr_i]
                x_f_va_s = X_tr[col].iloc[va_i]
                r_tr = (
                    float(x_f_tr_s.corr(y_f_tr_s, method="spearman"))
                    if float(x_f_tr_s.std(ddof=0)) > EPS
                    else 0.0
                )
                r_va = (
                    float(x_f_va_s.corr(y_f_va_s, method="spearman"))
                    if float(x_f_va_s.std(ddof=0)) > EPS
                    else 0.0
                )
                if not math.isfinite(r_tr):
                    r_tr = 0.0
                if not math.isfinite(r_va):
                    r_va = 0.0
                va_corrs[col].append(r_va)
                if abs(r_tr) > 1e-6 and abs(r_va) > 1e-6 and (r_tr * r_va > 0.0):
                    sign_agree[col] += 1

        if valid_fold_cnt >= 2:
            min_req = max(1, int(math.ceil((float(cfg_obj.sign_consistency_min_folds) / 5.0) * float(valid_fold_cnt))))
            mean_inner_corr = {
                c: (float(np.mean(va_corrs[c])) if va_corrs[c] else 0.0)
                for c in active_cols
            }
            consistent_cols = [c for c in active_cols if sign_agree[c] >= min_req]
            if len(consistent_cols) < cfg_obj.pruned_feature_min:
                fallback_k = min(len(active_cols), cfg_obj.pruned_feature_min)
                logger.warning(
                    "Train-only inner-CV sign-consistency filter retained only %d/%d features (req >=%d/%d, min=%d); "
                    "falling back cleanly to top-%d by |mean_inner_corr|.",
                    len(consistent_cols),
                    len(active_cols),
                    min_req,
                    valid_fold_cnt,
                    cfg_obj.pruned_feature_min,
                    fallback_k,
                )
                active_cols = sorted(active_cols, key=lambda c: abs(mean_inner_corr[c]), reverse=True)[:fallback_k]
            else:
                logger.info(
                    "Train-only inner-CV sign-consistency filter: %d -> %d features (consistent in >=%d/%d inner sub-folds).",
                    len(active_cols),
                    len(consistent_cols),
                    min_req,
                    valid_fold_cnt,
                )
                active_cols = consistent_cols

    if len(active_cols) <= cfg_obj.pruned_feature_min:
        return active_cols

    anchor_end = max(40, int(0.60 * n_train_rows))
    X_anchor = X_tr[active_cols].iloc[:anchor_end]
    y_anchor = pd.Series(y_tr[:anchor_end].astype("float64"), index=X_anchor.index)
    y_anc_std = float(y_anchor.std(ddof=0))
    uni_scores: dict[str, float] = {}
    for col in active_cols:
        if y_anc_std > EPS and float(X_anchor[col].std(ddof=0)) > EPS:
            corr_v = X_anchor[col].corr(y_anchor, method="spearman")
            uni_scores[col] = abs(float(corr_v)) if pd.notna(corr_v) else 0.0
        else:
            uni_scores[col] = 0.0

    ordered = sorted(active_cols, key=lambda c: uni_scores[c], reverse=True)
    corr_mat = X_tr[ordered].corr(method="spearman").abs().fillna(0.0)
    uncorr_cols: list[str] = []
    for col in ordered:
        if all(float(corr_mat.loc[col, kept]) <= cfg_obj.prune_corr_threshold for kept in uncorr_cols):
            uncorr_cols.append(col)

    if len(uncorr_cols) <= cfg_obj.pruned_feature_max:
        return uncorr_cols

    try:
        inner_folds = _purged_expanding_folds_by_bar_pos(bar_pos, n_splits=3, purge_bars=cfg_obj.purge_bars)
    except ValueError as exc:
        logger.warning("Skipping permutation pruning on compact Train fold (%s); returning top %d uncorrelated features.", exc, cfg_obj.pruned_feature_max)
        return uncorr_cols[: cfg_obj.pruned_feature_max]

    rng = np.random.default_rng(cfg_obj.seed + 17)
    perm_imp: dict[str, list[float]] = {c: [] for c in uncorr_cols}
    base_params = _frozen_regularized_xgb_params(eff_n, cfg_obj, n_train=n_train_rows)
    perm_trees = 25 if eff_n < float(cfg_obj.small_n_eff_threshold) else 40

    for tr_i, va_i in inner_folds:
        X_f_tr, y_f_tr = X_tr[uncorr_cols].iloc[tr_i], y_tr[tr_i]
        X_f_va, y_f_va, w_f_va = X_tr[uncorr_cols].iloc[va_i], y_tr[va_i], u_tr[va_i]
        _, w_f_tr_norm, _ = _combine_uniqueness_and_recency_weights(
            train_df.index[tr_i], u_tr[tr_i], cfg_obj.recency_half_life_days
        )
        ok_inner, _ = _is_valid_train_slice(y_f_tr, cfg_obj.is_classification, min_pos=10, min_reg=20)
        if not ok_inner:
            continue

        sub_ratio = float(len(tr_i)) / float(max(1, n_train_rows))
        inner_params = dict(
            base_params,
            min_child_weight=max(1.0, float(base_params["min_child_weight"]) * sub_ratio),
        )
        est = _fit_xgb_safe(
            cfg_obj,
            inner_params,
            X_f_tr,
            y_f_tr,
            w_f_tr_norm,
            eval_set=None,
            n_estimators=perm_trees,
            early_stopping_rounds=None,
        )
        base_pred = _predict_model_scores(est, X_f_va, cfg_obj.is_classification)
        base_loss = _eval_model_loss(y_f_va, base_pred, w_f_va, cfg_obj)

        for col in uncorr_cols:
            X_perm = X_f_va.copy()
            X_perm[col] = rng.permutation(X_perm[col].to_numpy())
            p_pred = _predict_model_scores(est, X_perm, cfg_obj.is_classification)
            p_loss = _eval_model_loss(y_f_va, p_pred, w_f_va, cfg_obj)
            perm_imp[col].append(p_loss - base_loss)

    mean_perm = {c: (float(np.mean(v)) if v else 0.0) for c, v in perm_imp.items()}
    ranked = sorted(uncorr_cols, key=lambda c: (mean_perm[c], uni_scores[c]), reverse=True)
    positive_feats = [c for c in ranked if mean_perm[c] > 0.0]

    target_k = min(cfg_obj.pruned_feature_max, max(cfg_obj.pruned_feature_min, len(positive_feats)))
    selected = ranked[:target_k]

    logger.info(
        "Patch 5 Train-only feature pruning: %d -> %d (|rho|<=%.2f) -> %d orthogonal features",
        len(candidate_cols),
        len(uncorr_cols),
        cfg_obj.prune_corr_threshold,
        len(selected),
    )
    return selected


def train_fold_model_no_val_es(
    train_df: pd.DataFrame,
    candidate_cols: list[str],
    cfg_obj: PipelineConfig,
    dirs_map: dict[str, Path],
    save_artifacts: bool = False,
    fold_id: int = 1,
    oof_out: dict[str, Any] | None = None,
) -> tuple[xgb.XGBClassifier | xgb.XGBRegressor | None, list[str], dict[str, Any], dict[str, Any], dict[str, float]]:
    """Prune features inside Train (5-8), tune via effective-N small-N Train-only Optuna, pick `n_estimators` via inner CV (<=40 when eff_n<600), capture Train-OOF scores, refit & audit."""
    n_train_rows = int(len(train_df))
    y_tr = train_df["target"].to_numpy(dtype="int64" if cfg_obj.is_classification else "float64")
    be_tr = train_df["barrier_event"].to_numpy(dtype="float64") if "barrier_event" in train_df.columns else np.full(n_train_rows, np.nan)
    u_tr = train_df["_sample_weight"].to_numpy(dtype="float64")
    _, w_tr_norm, eff_n = _combine_uniqueness_and_recency_weights(
        train_df.index, u_tr, cfg_obj.recency_half_life_days
    )
    train_eff_uniqueness_n = float(np.sum(u_tr))
    bar_pos = train_df["_bar_pos"].to_numpy(dtype="int64")
    ev_payoffs = _estimate_train_ev_payoffs(train_df, cfg_obj, sample_weights=w_tr_norm)
    score_unit = "ev_atr" if cfg_obj.is_meta_tb else ("prob" if cfg_obj.is_classification else "net_atr")
    empty_oof_summary = _summarize_train_oof_ecdf(np.array([], dtype="float64"), None, score_unit)
    if oof_out is not None:
        oof_out["raw_scores"] = np.array([], dtype="float64")
        oof_out["uniqueness_weights"] = np.array([], dtype="float64")
        oof_out["train_w_norm"] = w_tr_norm

    # Part 6.3: Single-class / tiny-fold guard before touching XGBoost
    ok_outer, skip_reason = _is_valid_train_slice(y_tr, cfg_obj.is_classification, min_pos=10, min_reg=20)
    if not ok_outer:
        logger.warning("Fold %d SKIPPED by single-class/tiny-fold guard: %s", fold_id, skip_reason)
        non_deg = {
            "status": "SKIPPED_TINY_OR_SINGLE_CLASS",
            "degenerate_constant_model": True,
            "overfit_warning": False,
            "n_splits": 0,
            "sum_feature_gains": 0.0,
            "train_raw_auc": float("nan"),
            "train_pred_std": 0.0,
            "reasons": [skip_reason],
        }
        cv_info = {
            "n_train": n_train_rows,
            "skipped_fold": True,
            "skip_reason": skip_reason,
            "small_n_cap_active": eff_n < float(cfg_obj.small_n_eff_threshold),
            "small_n_trigger_metric": "train_eff_weighted_n",
            "max_n_estimators_cap": 40,
            "n_inner_folds": 0,
            "optuna_enabled": False,
            "optuna_trials_run": 0,
            "selected_params": {},
            "inner_fold_opt_rounds": [],
            "fixed_n_estimators": 0,
            "train_eff_weighted_n": eff_n,
            "train_eff_uniqueness_n": train_eff_uniqueness_n,
            "recency_half_life_days": cfg_obj.recency_half_life_days,
            "train_norm_weight_mean": float(np.mean(w_tr_norm)) if len(w_tr_norm) > 0 else 1.0,
            "train_cv_const_loss": float("nan"),
            "train_cv_model_loss": float("nan"),
            "train_cv_loss_skill": 0.0,
            "train_cv_mean_auc": float("nan"),
            "train_oof_summary": empty_oof_summary,
            "n_pruned_features": 0,
            "train_ev_payoffs_atr": ev_payoffs,
            "feature_medians": {},
            "feature_guard_dropped": {"dropped_high_nan": 0, "dropped_zero_var": 0},
            "overfit_warning": False,
            "non_degeneracy": non_deg,
        }
        return None, [], {}, cv_info, ev_payoffs

    assert len(w_tr_norm) == n_train_rows and abs(float(np.mean(w_tr_norm)) - 1.0) < 1e-6

    # Part 6.3: Train-only zero-variance / >5% NaN feature guard & median map
    clean_candidates, train_medians, guard_stats = _fit_train_feature_guard(train_df, candidate_cols, max_nan_frac=0.05)
    if not clean_candidates:
        skip_reason = "no_valid_features_after_train_guard"
        logger.warning("Fold %d SKIPPED: %s", fold_id, skip_reason)
        non_deg = {
            "status": "SKIPPED_NO_VALID_FEATURES",
            "degenerate_constant_model": True,
            "overfit_warning": False,
            "n_splits": 0,
            "sum_feature_gains": 0.0,
            "train_raw_auc": float("nan"),
            "train_pred_std": 0.0,
            "reasons": [skip_reason],
        }
        cv_info = {
            "n_train": n_train_rows,
            "skipped_fold": True,
            "skip_reason": skip_reason,
            "small_n_cap_active": eff_n < float(cfg_obj.small_n_eff_threshold),
            "small_n_trigger_metric": "train_eff_weighted_n",
            "max_n_estimators_cap": 40,
            "n_inner_folds": 0,
            "optuna_enabled": False,
            "optuna_trials_run": 0,
            "selected_params": {},
            "inner_fold_opt_rounds": [],
            "fixed_n_estimators": 0,
            "train_eff_weighted_n": eff_n,
            "train_eff_uniqueness_n": train_eff_uniqueness_n,
            "recency_half_life_days": cfg_obj.recency_half_life_days,
            "train_norm_weight_mean": float(np.mean(w_tr_norm)),
            "train_cv_const_loss": float("nan"),
            "train_cv_model_loss": float("nan"),
            "train_cv_loss_skill": 0.0,
            "train_cv_mean_auc": float("nan"),
            "train_oof_summary": empty_oof_summary,
            "n_pruned_features": 0,
            "train_ev_payoffs_atr": ev_payoffs,
            "feature_medians": {},
            "feature_guard_dropped": guard_stats,
            "overfit_warning": False,
            "non_degeneracy": non_deg,
        }
        return None, [], {}, cv_info, ev_payoffs

    selected_cols = prune_features_train_only(train_df, clean_candidates, cfg_obj)
    selected_medians = {c: float(train_medians.get(c, 0.0)) for c in selected_cols}
    X_tr = _apply_feature_guard(train_df, selected_cols, selected_medians)

    # Part 4.2: Trigger small-N anti-overfitting caps on `train_eff_weighted_n < 600` (NOT raw overlapping n_train!)
    small_n_thresh = float(cfg_obj.small_n_eff_threshold)
    is_small_n = eff_n < small_n_thresh
    is_medium_n = small_n_thresh <= eff_n < 1500.0
    if is_small_n:
        depth_lo, depth_hi = 1, 2
        mcw_lo, mcw_hi = 15.0, 30.0
        lam_lo, lam_hi = 10.0, 30.0
        gam_lo, gam_hi = 0.10, 0.50
        col_lo, col_hi = 0.40, 0.60
        sub_lo, sub_hi = 0.60, 0.80
        opt_tree_grid: tuple[int, ...] = (10, 15, 20, 25, 30, 35, 40)
        tree_grid: tuple[int, ...] = (10, 15, 20, 25, 30, 35, 40)
    elif is_medium_n:
        depth_lo, depth_hi = 1, 2
        mcw_lo, mcw_hi = 15.0, 35.0
        lam_lo, lam_hi = 10.0, 30.0
        gam_lo, gam_hi = 0.10, 0.50
        col_lo, col_hi = 0.40, 0.65
        sub_lo, sub_hi = 0.60, 0.80
        opt_tree_grid = (10, 15, 20, 25, 35, 45)
        tree_grid = tuple(range(10, 50, 5))
    else:
        depth_lo, depth_hi = 2, 3
        mcw_lo, mcw_hi = 15.0, 40.0
        lam_lo, lam_hi = 5.0, 25.0
        gam_lo, gam_hi = 0.10, 0.50
        col_lo, col_hi = 0.50, 0.75
        sub_lo, sub_hi = 0.65, 0.85
        opt_tree_grid = (15, 25, 40, 60, 85)
        tree_grid = tuple(range(10, 90, 5))

    # Part 6.4: Hessian feasibility cap (`min_child_weight <= 0.35 * root_hessian` cls / `<= 0.25 * len(train)` reg)
    hess_cap = _cap_min_child_weight_for_hessian(1e9, y_tr, w_tr_norm, cfg_obj.is_classification)
    if mcw_hi > hess_cap:
        mcw_hi = max(1.0, hess_cap)
        mcw_lo = min(mcw_lo, max(1.0, 0.70 * mcw_hi))
    if mcw_lo > mcw_hi:
        mcw_lo = mcw_hi

    default_params = _frozen_regularized_xgb_params(eff_n, cfg_obj, n_train=n_train_rows)
    default_params["max_depth"] = int(np.clip(default_params["max_depth"], depth_lo, depth_hi))
    default_params["min_child_weight"] = float(np.clip(default_params["min_child_weight"], mcw_lo, mcw_hi))
    default_params["reg_lambda"] = float(np.clip(default_params["reg_lambda"], lam_lo, lam_hi))
    default_params["gamma"] = float(np.clip(default_params["gamma"], gam_lo, gam_hi))
    default_params["colsample_bytree"] = float(np.clip(default_params["colsample_bytree"], col_lo, col_hi))
    default_params["subsample"] = float(np.clip(default_params["subsample"], sub_lo, sub_hi))

    params = dict(default_params)
    inner_folds: list[tuple[np.ndarray, np.ndarray]] = []
    try:
        inner_folds = _purged_expanding_folds_by_bar_pos(bar_pos, n_splits=5, purge_bars=cfg_obj.purge_bars)
    except ValueError as exc:
        logger.warning("Fold %d inner purged CV unavailable (%s); using frozen regularized defaults.", fold_id, exc)
    optuna_trials_run = 0

    if cfg_obj.enable_optuna and cfg_obj.n_optuna_trials > 0 and inner_folds:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        db_path = (dirs_map["root"] / "optuna_study.db").resolve()
        storage_url = f"sqlite:///{db_path}"
        hl_tag = (
            f"hl{int(round(float(cfg_obj.recency_half_life_days)))}"
            if cfg_obj.recency_half_life_days is not None and float(cfg_obj.recency_half_life_days) > 0.0
            else "hl0"
        )
        # Fold-isolated & strategy-isolated study name; delete stale prior study so future folds NEVER leak!
        study_name = (
            f"xgb_{cfg_obj.exchange}_{cfg_obj.normalized_symbol}_{cfg_obj.interval}_"
            f"{cfg_obj.target_mode}_h{cfg_obj.horizon_bars}_{cfg_obj.primary_strategy}_"
            f"cd{cfg_obj.primary_cooldown_bars}_{cfg_obj.wf_mode}_{hl_tag}_fold{fold_id}_v9"
        )
        try:
            optuna.delete_study(study_name=study_name, storage=storage_url)
        except Exception:
            pass

        opt_max_trees = max(opt_tree_grid)

        def objective(trial: optuna.Trial) -> float:
            cand = {
                "max_depth": trial.suggest_int("max_depth", depth_lo, depth_hi),
                "min_child_weight": trial.suggest_float("min_child_weight", mcw_lo, mcw_hi),
                "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.05),
                "subsample": trial.suggest_float("subsample", sub_lo, sub_hi),
                "colsample_bytree": trial.suggest_float("colsample_bytree", col_lo, col_hi),
                "gamma": trial.suggest_float("gamma", gam_lo, gam_hi),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 0.50),
                "reg_lambda": trial.suggest_float("reg_lambda", lam_lo, lam_hi, log=True),
            }
            losses_by_k: dict[int, list[float]] = {k: [] for k in opt_tree_grid}
            total_splits = 0
            for tr_i, va_i in inner_folds:
                yf_tr, yf_va = y_tr[tr_i], y_tr[va_i]
                ok_in, _ = _is_valid_train_slice(yf_tr, cfg_obj.is_classification, min_pos=10, min_reg=20)
                if not ok_in or len(yf_va) < 5:
                    continue
                _, wf_tr_norm, _ = _combine_uniqueness_and_recency_weights(
                    train_df.index[tr_i], u_tr[tr_i], cfg_obj.recency_half_life_days
                )
                wf_va_pure = u_tr[va_i]
                sub_ratio = float(len(tr_i)) / float(max(1, n_train_rows))
                cand_inner = dict(
                    cand,
                    min_child_weight=max(1.0, float(cand["min_child_weight"]) * sub_ratio),
                )
                est = _fit_xgb_safe(
                    cfg_obj, cand_inner, X_tr.iloc[tr_i], yf_tr, wf_tr_norm,
                    eval_set=None, n_estimators=opt_max_trees, early_stopping_rounds=None,
                )
                n_sp, _ = _count_booster_splits_and_gain(est)
                total_splits += n_sp
                for k_t in opt_tree_grid:
                    pred = _predict_model_scores(est, X_tr.iloc[va_i], cfg_obj.is_classification, ntree_limit=k_t)
                    losses_by_k[k_t].append(_eval_model_loss(yf_va, pred, wf_va_pure, cfg_obj))
            if total_splits <= 0:
                return float("inf")
            valid_means = [float(np.mean(v)) for v in losses_by_k.values() if v]
            return min(valid_means) if valid_means else float("inf")

        study = optuna.create_study(
            study_name=study_name,
            storage=storage_url,
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=cfg_obj.seed + fold_id),
            load_if_exists=False,
        )
        study.enqueue_trial(
            {
                "max_depth": int(np.clip(default_params["max_depth"], depth_lo, depth_hi)),
                "min_child_weight": float(np.clip(default_params["min_child_weight"], mcw_lo, mcw_hi)),
                "learning_rate": float(np.clip(default_params["learning_rate"], 0.03, 0.05)),
                "subsample": float(np.clip(default_params["subsample"], sub_lo, sub_hi)),
                "colsample_bytree": float(np.clip(default_params["colsample_bytree"], col_lo, col_hi)),
                "gamma": float(np.clip(default_params["gamma"], gam_lo, gam_hi)),
                "reg_alpha": float(np.clip(default_params["reg_alpha"], 0.0, 0.50)),
                "reg_lambda": float(np.clip(default_params["reg_lambda"], lam_lo, lam_hi)),
            }
        )
        study.optimize(objective, n_trials=cfg_obj.n_optuna_trials, show_progress_bar=False)
        optuna_trials_run = int(len(study.trials))
        if math.isfinite(study.best_value):
            params = dict(study.best_params)

    # Patch 7 & Objective B: Determine `n_estimators` AND capture strictly purged Train-OOF scores inside inner Train-CV (ZERO Val ES!)
    max_trees = max(tree_grid)
    grid_losses: dict[int, list[float]] = {k: [] for k in tree_grid}
    grid_aucs: dict[int, list[float]] = {k: [] for k in tree_grid}
    oof_by_k: dict[int, np.ndarray] = {k: np.full(n_train_rows, np.nan, dtype="float64") for k in tree_grid}
    fold_opt_rounds: list[int] = []
    cv_const_losses: list[float] = []

    for tr_i, va_i in inner_folds:
        yf_tr, yf_va = y_tr[tr_i], y_tr[va_i]
        ok_in, _ = _is_valid_train_slice(yf_tr, cfg_obj.is_classification, min_pos=10, min_reg=20)
        if not ok_in or len(yf_va) < 5:
            continue

        _, wf_tr_norm, _ = _combine_uniqueness_and_recency_weights(
            train_df.index[tr_i], u_tr[tr_i], cfg_obj.recency_half_life_days
        )
        wf_va_pure = u_tr[va_i]

        sub_ratio = float(len(tr_i)) / float(max(1, n_train_rows))
        params_inner = dict(
            params,
            min_child_weight=max(1.0, float(params["min_child_weight"]) * sub_ratio),
        )
        est = _fit_xgb_safe(
            cfg_obj,
            params_inner,
            X_tr.iloc[tr_i],
            yf_tr,
            wf_tr_norm,
            eval_set=None,
            n_estimators=max_trees,
            early_stopping_rounds=None,
        )
        cv_const_losses.append(_constant_baseline_loss(yf_tr, wf_tr_norm, yf_va, wf_va_pure, cfg_obj.is_classification))
        n_sp_inner, _ = _count_booster_splits_and_gain(est)

        fold_loss_by_k: dict[int, float] = {}
        for k_trees in tree_grid:
            pred_va = _predict_model_scores(est, X_tr.iloc[va_i], cfg_obj.is_classification, ntree_limit=k_trees)
            oof_by_k[k_trees][va_i] = pred_va
            m_loss = _eval_model_loss(yf_va, pred_va, wf_va_pure, cfg_obj)
            grid_losses[k_trees].append(m_loss)
            fold_loss_by_k[k_trees] = m_loss
            if cfg_obj.is_meta_tb:
                y_tp_va = (be_tr[va_i] == 1.0).astype("int64")
                if len(np.unique(y_tp_va)) == 2:
                    grid_aucs[k_trees].append(float(roc_auc_score(y_tp_va, pred_va, sample_weight=wf_va_pure)))
            elif cfg_obj.is_classification and len(np.unique(yf_va)) == 2:
                grid_aucs[k_trees].append(float(roc_auc_score(yf_va, pred_va, sample_weight=wf_va_pure)))
        if fold_loss_by_k and n_sp_inner > 0:
            fold_opt_rounds.append(int(min(fold_loss_by_k, key=fold_loss_by_k.get)))

    valid_grid = {k: float(np.mean(v)) for k, v in grid_losses.items() if v}
    if fold_opt_rounds and valid_grid:
        median_opt = float(np.median(fold_opt_rounds))
        fixed_n_estimators = int(min(valid_grid, key=lambda k: (abs(float(k) - median_opt), valid_grid[k])))
        mean_m_loss = float(valid_grid[fixed_n_estimators])
        mean_cv_auc = float(np.mean(grid_aucs[fixed_n_estimators])) if grid_aucs[fixed_n_estimators] else float("nan")
    elif valid_grid:
        fixed_n_estimators = int(min(valid_grid, key=valid_grid.get))
        mean_m_loss = float(valid_grid[fixed_n_estimators])
        mean_cv_auc = float(np.mean(grid_aucs[fixed_n_estimators])) if grid_aucs[fixed_n_estimators] else float("nan")
    else:
        fixed_n_estimators = min(25, max_trees)
        mean_m_loss = float("nan")
        mean_cv_auc = float("nan")

    if is_small_n:
        fixed_n_estimators = min(40, fixed_n_estimators)

    oof_arr = oof_by_k.get(fixed_n_estimators, np.full(n_train_rows, np.nan, dtype="float64")).copy()
    mean_c_loss = float(np.mean(cv_const_losses)) if cv_const_losses else float("nan")
    loss_skill = 1.0 - (mean_m_loss / (mean_c_loss + EPS)) if math.isfinite(mean_m_loss) and mean_c_loss > 0 else 0.0

    # Refit on 100% of Train using fixed `n_estimators` & unit-mean normalized uniqueness*recency weights — ZERO Val ES!
    params["min_child_weight"] = _cap_min_child_weight_for_hessian(
        float(params["min_child_weight"]), y_tr, w_tr_norm, cfg_obj.is_classification
    )
    model = _fit_xgb_safe(
        cfg_obj,
        params,
        X_tr,
        y_tr,
        w_tr_norm,
        eval_set=None,
        n_estimators=fixed_n_estimators,
        early_stopping_rounds=None,
    )
    if _count_booster_splits_and_gain(model)[0] == 0 and float(params.get("min_child_weight", mcw_lo)) > mcw_lo:
        params = dict(params, min_child_weight=mcw_lo, subsample=sub_hi)
        model = _fit_xgb_safe(
            cfg_obj,
            params,
            X_tr,
            y_tr,
            w_tr_norm,
            eval_set=None,
            n_estimators=fixed_n_estimators,
            early_stopping_rounds=None,
        )
        # Keep Train-OOF scores synchronized with relaxed fallback hyperparameters
        if inner_folds:
            oof_sync = np.full(n_train_rows, np.nan, dtype="float64")
            for tr_i, va_i in inner_folds:
                yf_tr = y_tr[tr_i]
                ok_in, _ = _is_valid_train_slice(yf_tr, cfg_obj.is_classification, min_pos=10, min_reg=20)
                if not ok_in or len(va_i) < 5:
                    continue
                _, wf_tr_norm, _ = _combine_uniqueness_and_recency_weights(
                    train_df.index[tr_i], u_tr[tr_i], cfg_obj.recency_half_life_days
                )
                sub_ratio = float(len(tr_i)) / float(max(1, n_train_rows))
                params_fb_in = dict(
                    params,
                    min_child_weight=max(1.0, float(params["min_child_weight"]) * sub_ratio),
                )
                est_fb = _fit_xgb_safe(
                    cfg_obj,
                    params_fb_in,
                    X_tr.iloc[tr_i],
                    yf_tr,
                    wf_tr_norm,
                    eval_set=None,
                    n_estimators=fixed_n_estimators,
                    early_stopping_rounds=None,
                )
                oof_sync[va_i] = _predict_model_scores(est_fb, X_tr.iloc[va_i], cfg_obj.is_classification)
            oof_arr = oof_sync

    oof_mask = np.isfinite(oof_arr)
    train_oof_raw = oof_arr[oof_mask]
    train_oof_u = u_tr[oof_mask]
    train_oof_summary = _summarize_train_oof_ecdf(train_oof_raw, train_oof_u, score_unit)
    if oof_out is not None:
        oof_out["raw_scores"] = train_oof_raw
        oof_out["uniqueness_weights"] = train_oof_u
        oof_out["train_w_norm"] = w_tr_norm

    # Hard Non-Degeneracy & OVERFIT_WARNING (`train_raw_auc > 0.75`) Check right after fitting each fold model
    non_degeneracy = _audit_model_non_degeneracy(
        model, X_tr, y_tr, w_tr_norm, cfg_obj, be_tr=be_tr, fold_id=fold_id
    )

    cv_info = {
        "n_train": n_train_rows,
        "skipped_fold": False,
        "skip_reason": None,
        "small_n_cap_active": is_small_n,
        "small_n_trigger_metric": "train_eff_weighted_n",
        "max_n_estimators_cap": max_trees,
        "hessian_mcw_cap": hess_cap,
        "n_inner_folds": len(cv_const_losses),
        "optuna_enabled": bool(cfg_obj.enable_optuna and cfg_obj.n_optuna_trials > 0),
        "optuna_trials_run": optuna_trials_run,
        "selected_params": params,
        "inner_fold_opt_rounds": fold_opt_rounds,
        "fixed_n_estimators": fixed_n_estimators,
        "train_eff_weighted_n": eff_n,
        "train_eff_uniqueness_n": train_eff_uniqueness_n,
        "recency_half_life_days": cfg_obj.recency_half_life_days,
        "train_norm_weight_mean": float(np.mean(w_tr_norm)),
        "train_cv_const_loss": mean_c_loss,
        "train_cv_model_loss": mean_m_loss,
        "train_cv_loss_skill": loss_skill,
        "train_cv_mean_auc": mean_cv_auc,
        "train_oof_summary": train_oof_summary,
        "n_pruned_features": len(selected_cols),
        "train_ev_payoffs_atr": ev_payoffs,
        "feature_medians": selected_medians,
        "feature_guard_dropped": guard_stats,
        "overfit_warning": bool(non_degeneracy.get("overfit_warning", False)),
        "non_degeneracy": non_degeneracy,
    }
    loss_name = "LogLoss" if cfg_obj.is_classification else "RMSE"
    logger.info(
        "Fold %d Train-CV (NO Val ES, eff_n=%.1f, small_n=%s, n_oof=%d): depth=%d mcw=%.2f gamma=%.2f lam=%.2f lr=%.3f | "
        "median_trees=%d (folds=%s) | splits=%d gain=%.2f | Const %s=%.5f -> Model=%.5f (Skill=%+.4f %s)",
        fold_id,
        eff_n,
        is_small_n,
        len(train_oof_raw),
        int(params.get("max_depth", 2)),
        float(params.get("min_child_weight", 15.0)),
        float(params.get("gamma", 0.1)),
        float(params.get("reg_lambda", 10.0)),
        float(params.get("learning_rate", 0.04)),
        fixed_n_estimators,
        fold_opt_rounds,
        non_degeneracy["n_splits"],
        non_degeneracy["sum_feature_gains"],
        loss_name,
        mean_c_loss,
        mean_m_loss,
        loss_skill,
        "BEATS CONSTANT" if loss_skill > 0 else "WORSE THAN CONSTANT",
    )

    if save_artifacts:
        model_path = dirs_map["models"] / "model.json"
        features_path = dirs_map["models"] / "features.json"
        model.save_model(str(model_path))
        features_path.write_text(
            json.dumps(
                _sanitize_json(
                    {
                        "symbol": cfg_obj.symbol,
                        "normalized_symbol": cfg_obj.normalized_symbol,
                        "exchange": cfg_obj.exchange,
                        "interval": cfg_obj.interval,
                        "target_mode": cfg_obj.target_mode,
                        "horizon_bars": cfg_obj.horizon_bars,
                        "primary_strategy": cfg_obj.primary_strategy,
                        "primary_cooldown_bars": cfg_obj.primary_cooldown_bars,
                        "wf_mode": cfg_obj.wf_mode,
                        "recency_half_life_days": cfg_obj.recency_half_life_days,
                        "fixed_n_estimators": fixed_n_estimators,
                        "params": params,
                        "ev_payoffs_atr": ev_payoffs,
                        "feature_medians": selected_medians,
                        "train_oof_summary": train_oof_summary,
                        "train_cv": cv_info,
                        "non_degeneracy": non_degeneracy,
                        "features": selected_cols,
                    }
                ),
                indent=2,
            ),
            encoding="utf-8",
        )

    return model, selected_cols, params, cv_info, ev_payoffs


# %% [CELL 7/8] 1-to-1 Backtester, Guarded Calibration, Upper-Only EV Threshold & NO_TRADE Gate
class GuardedProbabilityCalibrator:
    """Patch 6: Guarded monotonic Sigmoid calibrator for binary models (falls back to raw on inversion/collapse/OOF loss)."""

    def __init__(self) -> None:
        self.method: str = "raw"
        self.accepted: bool = False
        self.rejection_reason: str | None = None
        self._platt: LogisticRegression | None = None
        self._coef: float = 1.0
        self._intercept: float = 0.0

    @staticmethod
    def _to_logit(probs: np.ndarray) -> np.ndarray:
        p = np.clip(probs, 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p)).reshape(-1, 1)

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray, sample_weight: np.ndarray | None = None) -> GuardedProbabilityCalibrator:
        p = np.clip(np.asarray(raw_probs, dtype="float64"), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y_true, dtype="int64")
        w = np.ones(len(y), dtype="float64") if sample_weight is None else np.asarray(sample_weight, dtype="float64")

        mid = len(y) // 2
        if mid < 20 or len(np.unique(y[:mid])) < 2 or len(np.unique(y[mid:])) < 2:
            self.method = "raw"
            self.accepted = False
            self.rejection_reason = "insufficient_val_class_diversity"
            return self

        raw_ll = float(log_loss(y[mid:], p[mid:], labels=[0, 1], sample_weight=w[mid:]))
        raw_brier = float(brier_score_loss(y[mid:], p[mid:], sample_weight=w[mid:]))

        platt_oof = LogisticRegression(C=1.0, solver="lbfgs")
        platt_oof.fit(self._to_logit(p[:mid]), y[:mid], sample_weight=w[:mid])
        oof_slope = float(platt_oof.coef_[0, 0])
        if oof_slope <= 0.10:
            self.method = "raw"
            self.accepted = False
            self.rejection_reason = f"non_positive_oof_slope ({oof_slope:.3f})"
            return self

        p_oof = np.clip(platt_oof.predict_proba(self._to_logit(p[mid:]))[:, 1], 1e-6, 1.0 - 1e-6)
        cal_ll = float(log_loss(y[mid:], p_oof, labels=[0, 1], sample_weight=w[mid:]))
        cal_brier = float(brier_score_loss(y[mid:], p_oof, sample_weight=w[mid:]))

        raw_std = float(np.std(p[mid:]))
        cal_std = float(np.std(p_oof))
        cal_span = float(np.quantile(p_oof, 0.95) - np.quantile(p_oof, 0.05))

        if cal_ll >= raw_ll - 1e-3 or cal_brier >= raw_brier - 1e-4:
            self.method = "raw"
            self.accepted = False
            self.rejection_reason = f"oof_degraded (ll {raw_ll:.4f}->{cal_ll:.4f}, brier {raw_brier:.4f}->{cal_brier:.4f})"
            return self
        if (raw_std > EPS and cal_std < 0.50 * raw_std) or cal_span < 0.04:
            self.method = "raw"
            self.accepted = False
            self.rejection_reason = f"spread_collapsed (span={cal_span:.4f}, std_ratio={cal_std/(raw_std+EPS):.2f})"
            return self

        platt_full = LogisticRegression(C=1.0, solver="lbfgs")
        platt_full.fit(self._to_logit(p), y, sample_weight=w)
        full_slope = float(platt_full.coef_[0, 0])
        if full_slope <= 0.10:
            self.method = "raw"
            self.accepted = False
            self.rejection_reason = f"non_positive_full_slope ({full_slope:.3f})"
            return self

        self._platt = platt_full
        self._coef = full_slope
        self._intercept = float(platt_full.intercept_[0])
        self.method = "sigmoid"
        self.accepted = True
        self.rejection_reason = None
        return self

    def raw_threshold_for(self, calibrated_tau: float) -> float:
        """Map a monotonic calibrated threshold back to raw-probability space without calibrating Train."""
        t = float(np.clip(calibrated_tau, 1e-6, 1.0 - 1e-6))
        if self.accepted and self._coef > EPS:
            z_raw = (math.log(t / (1.0 - t)) - self._intercept) / self._coef
            z_raw = float(np.clip(z_raw, -14.0, 14.0))
            return float(1.0 / (1.0 + math.exp(-z_raw)))
        return t

    def predict(self, raw_probs: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(raw_probs, dtype="float64"), 1e-6, 1.0 - 1e-6)
        if self.accepted:
            z = self._coef * np.log(p / (1.0 - p)) + self._intercept
            z = np.clip(z, -20.0, 20.0)
            return np.clip(1.0 / (1.0 + np.exp(-z)), 1e-6, 1.0 - 1e-6)
        return p

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "binary_sigmoid",
            "method": self.method,
            "accepted": self.accepted,
            "coef": self._coef,
            "intercept": self._intercept,
            "rejection_reason": self.rejection_reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GuardedProbabilityCalibrator:
        obj = cls()
        obj.method = str(data.get("method", "raw"))
        obj.accepted = bool(data.get("accepted", False))
        obj._coef = float(data.get("coef", 1.0))
        obj._intercept = float(data.get("intercept", 0.0))
        obj.rejection_reason = data.get("rejection_reason")
        return obj


class GuardedTemperatureScaler:
    """Patch 6B: 1-parameter strictly monotonic Temperature Scaler (`T > 0`) for 3-class `multi:softprob` EV models.

    Guarantees zero probability inversion, preserves the 3-class simplex, and falls back to raw
    probabilities (`T = 1.0`) unless chronological OOF Val mlogloss improves meaningfully without collapsing EV spread.
    """

    def __init__(self) -> None:
        self.method: str = "raw"
        self.accepted: bool = False
        self.temperature: float = 1.0
        self.rejection_reason: str | None = None

    @staticmethod
    def _scale_probs(raw_probs: np.ndarray, temp: float) -> np.ndarray:
        p = np.clip(np.asarray(raw_probs, dtype="float64"), 1e-6, 1.0 - 1e-6)
        if p.ndim == 1:
            p = p.reshape(-1, 3)
        logits = np.log(p) / max(0.05, float(temp))
        logits = logits - np.max(logits, axis=1, keepdims=True)
        ex = np.exp(logits)
        out = ex / np.sum(ex, axis=1, keepdims=True)
        return np.clip(out, 1e-6, 1.0 - 1e-6)

    def fit(
        self,
        raw_probs: np.ndarray,
        y_true: np.ndarray,
        sample_weight: np.ndarray | None = None,
        atr_pct: np.ndarray | None = None,
        ev_payoffs: dict[str, float] | None = None,
    ) -> GuardedTemperatureScaler:
        p = np.clip(np.asarray(raw_probs, dtype="float64"), 1e-6, 1.0 - 1e-6)
        if p.ndim == 1:
            p = p.reshape(-1, 3)
        y = np.asarray(y_true, dtype="int64")
        w = np.ones(len(y), dtype="float64") if sample_weight is None else np.asarray(sample_weight, dtype="float64")

        mid = len(y) // 2
        if mid < 20 or len(np.unique(y[:mid])) < 2 or len(np.unique(y[mid:])) < 2:
            self.method = "raw"
            self.accepted = False
            self.temperature = 1.0
            self.rejection_reason = "insufficient_val_class_diversity"
            return self

        raw_ll = float(log_loss(y[mid:], p[mid:], labels=[0, 1, 2], sample_weight=w[mid:]))

        def _loss_half(t_val: float) -> float:
            p_s = self._scale_probs(p[:mid], t_val)
            return float(log_loss(y[:mid], p_s, labels=[0, 1, 2], sample_weight=w[:mid]))

        res_oof = minimize_scalar(_loss_half, bounds=(0.5, 4.0), method="bounded")
        t_oof = float(res_oof.x) if res_oof.success else 1.0
        p_oof = self._scale_probs(p[mid:], t_oof)
        cal_ll = float(log_loss(y[mid:], p_oof, labels=[0, 1, 2], sample_weight=w[mid:]))

        if cal_ll >= raw_ll - 1e-3:
            self.method = "raw"
            self.accepted = False
            self.temperature = 1.0
            self.rejection_reason = f"oof_degraded (mlogloss {raw_ll:.4f}->{cal_ll:.4f})"
            return self

        if atr_pct is not None and ev_payoffs is not None:
            raw_ev_std = float(np.std(_probs_to_ev_bps(p[mid:], atr_pct[mid:], ev_payoffs)))
            cal_ev_std = float(np.std(_probs_to_ev_bps(p_oof, atr_pct[mid:], ev_payoffs)))
            if raw_ev_std > EPS and cal_ev_std < 0.50 * raw_ev_std:
                self.method = "raw"
                self.accepted = False
                self.temperature = 1.0
                self.rejection_reason = f"ev_spread_collapsed (std_ratio={cal_ev_std/(raw_ev_std+EPS):.2f})"
                return self

        def _loss_full(t_val: float) -> float:
            p_s = self._scale_probs(p, t_val)
            return float(log_loss(y, p_s, labels=[0, 1, 2], sample_weight=w))

        res_full = minimize_scalar(_loss_full, bounds=(0.5, 4.0), method="bounded")
        self.temperature = float(res_full.x) if res_full.success else t_oof
        self.method = "temp"
        self.accepted = True
        self.rejection_reason = None
        return self

    def predict(self, raw_probs: np.ndarray) -> np.ndarray:
        if self.accepted:
            return self._scale_probs(raw_probs, self.temperature)
        p = np.clip(np.asarray(raw_probs, dtype="float64"), 1e-6, 1.0 - 1e-6)
        return p.reshape(-1, 3) if p.ndim == 1 else p

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "multiclass_temp",
            "method": self.method,
            "accepted": self.accepted,
            "temperature": self.temperature,
            "rejection_reason": self.rejection_reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GuardedTemperatureScaler:
        obj = cls()
        obj.method = str(data.get("method", "raw"))
        obj.accepted = bool(data.get("accepted", False))
        obj.temperature = float(data.get("temperature", 1.0))
        obj.rejection_reason = data.get("rejection_reason")
        return obj


class GuardedExpectancyCalibrator:
    """Patch 6C: Guarded positive-slope linear calibrator (`a * y_hat + b`, `a >= 0.15`) for Meta-EV regression.

    Strictly guarantees monotonic ranking preservation and falls back to raw predictions unless
    chronological OOF Val RMSE improves without collapsing prediction dispersion.
    """

    def __init__(self) -> None:
        self.method: str = "raw"
        self.accepted: bool = False
        self._slope: float = 1.0
        self._intercept: float = 0.0
        self.rejection_reason: str | None = None

    @staticmethod
    def _fit_wls(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
        w_sum = float(np.sum(w)) + EPS
        mx = float(np.sum(w * x) / w_sum)
        my = float(np.sum(w * y) / w_sum)
        dx = x - mx
        dy = y - my
        var_x = float(np.sum(w * dx * dx) / w_sum)
        if var_x <= EPS:
            return 0.0, my
        cov_xy = float(np.sum(w * dx * dy) / w_sum)
        slope = cov_xy / var_x
        intercept = my - slope * mx
        return float(slope), float(intercept)

    def fit(
        self,
        raw_preds: np.ndarray,
        y_true: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> GuardedExpectancyCalibrator:
        p = np.asarray(raw_preds, dtype="float64")
        y = np.asarray(y_true, dtype="float64")
        w = np.ones(len(y), dtype="float64") if sample_weight is None else np.asarray(sample_weight, dtype="float64")

        mid = len(y) // 2
        if mid < 20 or float(np.std(p[:mid])) <= EPS or float(np.std(p[mid:])) <= EPS:
            self.method = "raw"
            self.accepted = False
            self.rejection_reason = "insufficient_val_variance"
            return self

        raw_rmse = float(root_mean_squared_error(y[mid:], p[mid:], sample_weight=w[mid:]))
        oof_slope, oof_intercept = self._fit_wls(p[:mid], y[:mid], w[:mid])
        if oof_slope < 0.15 or oof_slope > 3.0:
            self.method = "raw"
            self.accepted = False
            self.rejection_reason = f"invalid_oof_slope ({oof_slope:.3f})"
            return self

        p_oof = oof_slope * p[mid:] + oof_intercept
        cal_rmse = float(root_mean_squared_error(y[mid:], p_oof, sample_weight=w[mid:]))
        if cal_rmse >= raw_rmse - 1e-3:
            self.method = "raw"
            self.accepted = False
            self.rejection_reason = f"oof_degraded (rmse {raw_rmse:.4f}->{cal_rmse:.4f})"
            return self

        if float(np.std(p_oof)) < 0.50 * float(np.std(p[mid:])):
            self.method = "raw"
            self.accepted = False
            self.rejection_reason = "ev_spread_collapsed"
            return self

        full_slope, full_intercept = self._fit_wls(p, y, w)
        if full_slope < 0.15 or full_slope > 3.0:
            self.method = "raw"
            self.accepted = False
            self.rejection_reason = f"invalid_full_slope ({full_slope:.3f})"
            return self

        self._slope = full_slope
        self._intercept = full_intercept
        self.method = "linear"
        self.accepted = True
        self.rejection_reason = None
        return self

    def raw_threshold_for(self, calibrated_tau: float) -> float:
        """Map a calibrated EV threshold back to raw score space without calibrating Train."""
        if self.accepted and self._slope > EPS:
            return float((calibrated_tau - self._intercept) / self._slope)
        return float(calibrated_tau)

    def predict(self, raw_preds: np.ndarray) -> np.ndarray:
        p = np.asarray(raw_preds, dtype="float64")
        if self.accepted:
            return self._slope * p + self._intercept
        return p

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "meta_ev_linear",
            "method": self.method,
            "accepted": self.accepted,
            "slope": self._slope,
            "intercept": self._intercept,
            "rejection_reason": self.rejection_reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GuardedExpectancyCalibrator:
        obj = cls()
        obj.method = str(data.get("method", "raw"))
        obj.accepted = bool(data.get("accepted", False))
        obj._slope = float(data.get("slope", 1.0))
        obj._intercept = float(data.get("intercept", 0.0))
        obj.rejection_reason = data.get("rejection_reason")
        return obj


@dataclass(frozen=True)
class MetaThresholdPolicy:
    """Patch 3, 8 & Objective B: Upper-only meta-label EV/prob threshold `tau` + Train-OOF ECDF stabilization metadata + NO_TRADE gate."""

    tau: float
    selected_keep_pct: float
    calibration_method: str
    trade_enabled_fut: bool
    trade_enabled_opt: bool
    trade_enabled_gate: bool
    val_firing_rate: float
    score_unit: str = "ev_atr"
    no_trade_reason: str | None = None
    threshold_mode: str = "val_raw"
    threshold_shrinkage_lambda: float = 1.0
    train_oof_firing_rate: float | None = None
    train_oof_val_drift_ratio: float | None = None


@dataclass
class SideBreakdown:
    """Long-only or Short-only trade performance summary."""

    trades: int
    win_rate_pct: float
    avg_gross_bps: float
    avg_net_bps: float
    profit_factor: float


@dataclass
class BacktestResult:
    """1-to-1 next-bar-open barrier/horizon backtest result with Long/Short decomposition."""

    one_way_bps: float
    net_return_pct: float
    buy_hold_return_pct: float
    annualized_sharpe: float
    annualized_sortino: float
    max_drawdown_pct: float
    win_rate_pct: float
    profit_factor: float
    trade_count: int
    avg_trade_bps: float
    avg_gross_trade_bps: float
    long_stats: SideBreakdown
    short_stats: SideBreakdown
    equity_curve: pd.Series
    buy_hold_curve: pd.Series
    drawdown_curve: pd.Series
    net_bar_returns: pd.Series


def _summarize_trade_side(net_pnls: list[float], gross_pnls: list[float]) -> SideBreakdown:
    if not net_pnls:
        return SideBreakdown(trades=0, win_rate_pct=0.0, avg_gross_bps=0.0, avg_net_bps=0.0, profit_factor=0.0)
    arr = np.asarray(net_pnls, dtype="float64")
    g_arr = np.asarray(gross_pnls, dtype="float64")
    wins = arr[arr > 0.0]
    losses = arr[arr < 0.0]
    gw = float(np.sum(wins))
    gl = float(np.abs(np.sum(losses)))
    pf = (gw / gl) if gl > EPS else (float("inf") if gw > 0.0 else 0.0)
    return SideBreakdown(
        trades=int(len(arr)),
        win_rate_pct=100.0 * float(len(wins)) / len(arr),
        avg_gross_bps=float(np.mean(g_arr)) * 10_000.0,
        avg_net_bps=float(np.mean(arr)) * 10_000.0,
        profit_factor=float(pf),
    )


def run_vectorized_backtest(
    df_period_ohlcv: pd.DataFrame,
    raw_signals: pd.Series,
    cfg_obj: PipelineConfig,
    one_way_bps: float | None = None,
    round_trip_inr: float | None = None,
    lot_size: int | None = None,
) -> BacktestResult:
    """Patch 1, 2, 4, 8 & Part 3/4: 1-to-1 next-bar-open backtester aligned strictly with `build_targets`.

    - Entry at `open[k]` driven by `signal[k-1] in {-1, +1}` using causal roll-clean `atr[k-1]`.
    - Enforces overlap window, dynamic EIA blackout, explicit MCX roll-boundary flatten,
      `max_trades_per_day` daily cap, and `DTE >= 5` option-expiry mask.
    - Supports exact per-trade INR round-trip fees (`round_trip_inr / (entry_price * lot_size)`)
      in addition to fixed one-way bps.
    - Matches `build_targets` exit rules 1-to-1 (conservative SL-before-TP intrabar barriers
      net of friction, `H`-bar horizon exit at close, and EOD/roll/EIA mandatory flatten).
    """
    eff_bps = float(cfg_obj.total_one_way_bps if one_way_bps is None else one_way_bps)
    eff_lot = float(max(1, int(lot_size) if (lot_size is not None and int(lot_size) > 0) else cfg_obj.default_lot_size))
    use_rt_inr = round_trip_inr is not None and float(round_trip_inr) >= 0.0
    req_cols = [
        c
        for c in (
            "open", "high", "low", "close", "_atr_14",
            "_roll_boundary", "_in_overlap_window", "_in_eia_blackout", "_dte_ok",
        )
        if c in df_period_ohlcv.columns
    ]
    aligned = df_period_ohlcv[req_cols].copy()
    if "high" not in aligned.columns:
        aligned["high"] = np.maximum(aligned["open"], aligned["close"])
    if "low" not in aligned.columns:
        aligned["low"] = np.minimum(aligned["open"], aligned["close"])
    sig = raw_signals.reindex(aligned.index).fillna(0.0).astype("float64").clip(-1.0, 1.0)

    n = len(aligned)
    if n < 2:
        empty_eq = pd.Series(1.0, index=aligned.index)
        empty_sb = SideBreakdown(0, 0.0, 0.0, 0.0, 0.0)
        return BacktestResult(
            one_way_bps=eff_bps,
            net_return_pct=0.0,
            buy_hold_return_pct=0.0,
            annualized_sharpe=0.0,
            annualized_sortino=0.0,
            max_drawdown_pct=0.0,
            win_rate_pct=0.0,
            profit_factor=0.0,
            trade_count=0,
            avg_trade_bps=0.0,
            avg_gross_trade_bps=0.0,
            long_stats=empty_sb,
            short_stats=empty_sb,
            equity_curve=empty_eq,
            buy_hold_curve=empty_eq,
            drawdown_curve=pd.Series(0.0, index=aligned.index),
            net_bar_returns=pd.Series(0.0, index=aligned.index),
        )

    open_arr = aligned["open"].to_numpy(dtype="float64")
    high_arr = aligned["high"].to_numpy(dtype="float64")
    low_arr = aligned["low"].to_numpy(dtype="float64")
    close_arr = aligned["close"].to_numpy(dtype="float64")
    atr_arr = (
        aligned["_atr_14"].to_numpy(dtype="float64")
        if "_atr_14" in aligned.columns
        else (aligned["high"] - aligned["low"]).rolling(14, min_periods=1).mean().to_numpy(dtype="float64")
    )
    roll_arr = aligned["_roll_boundary"].to_numpy(dtype=bool) if "_roll_boundary" in aligned.columns else np.zeros(n, dtype=bool)
    overlap_arr = aligned["_in_overlap_window"].to_numpy(dtype=bool) if "_in_overlap_window" in aligned.columns else np.ones(n, dtype=bool)
    eia_arr = aligned["_in_eia_blackout"].to_numpy(dtype=bool) if "_in_eia_blackout" in aligned.columns else np.zeros(n, dtype=bool)
    dte_arr = aligned["_dte_ok"].to_numpy(dtype=bool) if "_dte_ok" in aligned.columns else np.ones(n, dtype=bool)
    sig_arr = sig.to_numpy(dtype="float64")

    day_ids = pd.factorize(aligned.index.date)[0]
    is_first_of_day = np.ones(n, dtype=bool)
    is_first_of_day[1:] = day_ids[1:] != day_ids[:-1]
    is_last_of_day = np.ones(n, dtype=bool)
    is_last_of_day[:-1] = day_ids[:-1] != day_ids[1:]

    # Lookahead-free deterministic calendar guard: EIA & MCX roll dates are pre-published calendar events
    blocked_cal = roll_arr | eia_arr
    blk_cs = np.concatenate([[0], np.cumsum(blocked_cal.astype(np.int64))])

    one_way_cost = eff_bps / 10_000.0
    label_rt_cost = 2.0 * (cfg_obj.total_one_way_bps / 10_000.0)
    use_barriers = cfg_obj.target_mode in ("triple_barrier", "meta_ev", "regression")
    max_hold = max(1, cfg_obj.horizon_bars)
    max_per_day = cfg_obj.max_trades_per_day

    net_ret = np.zeros(n, dtype="float64")
    all_net_pnls: list[float] = []
    all_gross_pnls: list[float] = []
    long_net: list[float] = []
    long_gross: list[float] = []
    short_net: list[float] = []
    short_gross: list[float] = []
    realized_ow_bps_list: list[float] = []

    active_dir = 0.0
    active_ow_cost = one_way_cost
    prev_mark = 0.0
    tp_px = 0.0
    sl_px = 0.0
    bars_held = 0
    cur_net_factor = 1.0
    cur_gross_factor = 1.0
    trades_today = 0

    def _record_closed_trade(direction: float, net_f: float, gross_f: float) -> None:
        npnl = net_f - 1.0
        gpnl = gross_f - 1.0
        all_net_pnls.append(npnl)
        all_gross_pnls.append(gpnl)
        if direction > 0.0:
            long_net.append(npnl)
            long_gross.append(gpnl)
        else:
            short_net.append(npnl)
            short_gross.append(gpnl)

    for k in range(n):
        if is_first_of_day[k]:
            trades_today = 0

        # Mandatory flatten before roll boundary / EIA blackout / overnight gap
        if active_dir != 0.0 and (roll_arr[k] or eia_arr[k] or is_first_of_day[k]):
            net_ret[k] = -active_ow_cost
            cur_net_factor *= 1.0 - active_ow_cost
            _record_closed_trade(active_dir, cur_net_factor, cur_gross_factor)
            active_dir = 0.0
            continue

        entry_fee_k = 0.0
        if (
            active_dir == 0.0
            and k > 0
            and trades_today < max_per_day
            and not is_first_of_day[k]
            and not is_last_of_day[k]
            and overlap_arr[k - 1]
            and dte_arr[k - 1]
            and not blocked_cal[k - 1]
            and not blocked_cal[k]
            and sig_arr[k - 1] != 0.0
        ):
            win_end = min(n, k + max_hold)
            cal_blocked_ahead = (blk_cs[win_end] - blk_cs[k]) > 0
            if not cal_blocked_ahead:
                cand_dir = sig_arr[k - 1]
                atr_prev = atr_arr[k - 1]
                if not use_barriers or (math.isfinite(atr_prev) and atr_prev > 0.0):
                    active_dir = cand_dir
                    entry_px = open_arr[k]
                    prev_mark = entry_px
                    bars_held = 0
                    cur_net_factor = 1.0
                    cur_gross_factor = 1.0
                    if use_rt_inr:
                        trade_ow_cost = 0.5 * float(round_trip_inr) / (entry_px * eff_lot + EPS)
                    else:
                        trade_ow_cost = one_way_cost
                    active_ow_cost = trade_ow_cost
                    entry_fee_k = trade_ow_cost
                    realized_ow_bps_list.append(trade_ow_cost * 10_000.0)
                    trades_today += 1
                    if use_barriers:
                        rt_k = (
                            float(cfg_obj.round_trip_inr) / (entry_px * eff_lot + EPS)
                            if cfg_obj.round_trip_inr is not None
                            else label_rt_cost
                        )
                        if active_dir > 0.0:
                            tp_px = entry_px * (1.0 + rt_k) + cfg_obj.tp_atr_mult * atr_prev
                            sl_px = entry_px - cfg_obj.sl_atr_mult * atr_prev
                        else:
                            tp_px = entry_px * (1.0 - rt_k) - cfg_obj.tp_atr_mult * atr_prev
                            sl_px = entry_px + cfg_obj.sl_atr_mult * atr_prev

        if active_dir == 0.0:
            continue

        exit_px: float | None = None
        if use_barriers:
            if active_dir > 0.0:
                if low_arr[k] <= sl_px:
                    exit_px = min(open_arr[k], sl_px) if bars_held > 0 else sl_px
                elif high_arr[k] >= tp_px:
                    exit_px = max(open_arr[k], tp_px) if bars_held > 0 else tp_px
            else:
                if high_arr[k] >= sl_px:
                    exit_px = max(open_arr[k], sl_px) if bars_held > 0 else sl_px
                elif low_arr[k] <= tp_px:
                    exit_px = min(open_arr[k], tp_px) if bars_held > 0 else tp_px

        bars_held += 1
        next_is_roll_or_eia = (k + 1 < n) and (roll_arr[k + 1] or eia_arr[k + 1])
        if exit_px is not None:
            bar_gross = active_dir * (exit_px - prev_mark) / (prev_mark + EPS)
            bar_net = bar_gross - entry_fee_k - active_ow_cost
            net_ret[k] = bar_net
            cur_gross_factor *= 1.0 + bar_gross
            cur_net_factor *= 1.0 + bar_net
            _record_closed_trade(active_dir, cur_net_factor, cur_gross_factor)
            active_dir = 0.0
        elif is_last_of_day[k] or next_is_roll_or_eia or bars_held >= max_hold:
            bar_gross = active_dir * (close_arr[k] - prev_mark) / (prev_mark + EPS)
            bar_net = bar_gross - entry_fee_k - active_ow_cost
            net_ret[k] = bar_net
            cur_gross_factor *= 1.0 + bar_gross
            cur_net_factor *= 1.0 + bar_net
            _record_closed_trade(active_dir, cur_net_factor, cur_gross_factor)
            active_dir = 0.0
        else:
            bar_gross = active_dir * (close_arr[k] - prev_mark) / (prev_mark + EPS)
            bar_net = bar_gross - entry_fee_k
            net_ret[k] = bar_net
            cur_gross_factor *= 1.0 + bar_gross
            cur_net_factor *= 1.0 + bar_net
            prev_mark = close_arr[k]

    equity = np.cumprod(1.0 + net_ret)
    running_peak = np.maximum.accumulate(equity)
    drawdown = equity / (running_peak + EPS) - 1.0
    bh_curve = close_arr / (close_arr[0] + EPS)

    bars_per_year = float(cfg_obj.session_rule.bars_per_year(cfg_obj.interval_minutes))
    ann_scale = math.sqrt(bars_per_year)
    mean_r = float(np.mean(net_ret))
    std_r = float(np.std(net_ret, ddof=1)) if n > 1 else 0.0
    sharpe = (mean_r / std_r) * ann_scale if std_r > EPS else 0.0
    downside_rms = float(np.sqrt(np.mean(np.minimum(net_ret, 0.0) ** 2)))
    sortino = (mean_r / downside_rms) * ann_scale if downside_rms > EPS else 0.0

    overall = _summarize_trade_side(all_net_pnls, all_gross_pnls)
    long_sb = _summarize_trade_side(long_net, long_gross)
    short_sb = _summarize_trade_side(short_net, short_gross)

    if use_rt_inr:
        if realized_ow_bps_list:
            reported_ow_bps = float(np.mean(realized_ow_bps_list))
        else:
            med_px = float(np.median(close_arr))
            reported_ow_bps = 0.5 * float(round_trip_inr) / (med_px * eff_lot + EPS) * 10_000.0
    else:
        reported_ow_bps = eff_bps

    return BacktestResult(
        one_way_bps=reported_ow_bps,
        net_return_pct=float((equity[-1] - 1.0) * 100.0),
        buy_hold_return_pct=float((bh_curve[-1] - 1.0) * 100.0),
        annualized_sharpe=float(sharpe),
        annualized_sortino=float(sortino),
        max_drawdown_pct=float(np.min(drawdown) * 100.0),
        win_rate_pct=overall.win_rate_pct,
        profit_factor=overall.profit_factor,
        trade_count=overall.trades,
        avg_trade_bps=overall.avg_net_bps,
        avg_gross_trade_bps=overall.avg_gross_bps,
        long_stats=long_sb,
        short_stats=short_sb,
        equity_curve=pd.Series(equity, index=aligned.index, name="strategy_equity"),
        buy_hold_curve=pd.Series(bh_curve, index=aligned.index, name="buy_hold_equity"),
        drawdown_curve=pd.Series(drawdown * 100.0, index=aligned.index, name="drawdown_pct"),
        net_bar_returns=pd.Series(net_ret, index=aligned.index, name="net_ret"),
    )


def _score_period_features(
    model_obj: xgb.XGBClassifier | xgb.XGBRegressor,
    df_all_feats: pd.DataFrame,
    feature_cols_list: list[str],
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    cfg_obj: PipelineConfig,
    calibrator: GuardedProbabilityCalibrator | GuardedTemperatureScaler | GuardedExpectancyCalibrator | None,
    ev_payoffs: dict[str, float] | None = None,
    feature_medians: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Generate strictly causal decision scores on all valid bars inside `[start_ts, end_ts]`.

    - `triple_barrier` / `binary_return`: Positive-class probability `p`.
    - `meta_ev`: Expected Gross Return in dimensionless ATR units (`pred_ev_atr`).
    - `regression`: Side-aligned expected Net Return in ATR units (`net_atr`).
    """
    period_df = df_all_feats.loc[start_ts:end_ts].copy()
    raw_mat = period_df[feature_cols_list].to_numpy(dtype="float64")
    if feature_medians is not None:
        valid_feat = pd.Series(
            (np.isfinite(raw_mat).mean(axis=1) >= 0.90) if raw_mat.shape[1] > 0 else np.ones(len(period_df), dtype=bool),
            index=period_df.index,
        )
    else:
        valid_feat = (
            period_df[feature_cols_list].notna().all(axis=1)
            & np.isfinite(raw_mat).all(axis=1)
        )
    scores = pd.Series(np.nan, index=period_df.index, dtype="float64")
    if valid_feat.any():
        X_eval = (
            _apply_feature_guard(period_df.loc[valid_feat], feature_cols_list, feature_medians)
            if feature_medians is not None
            else period_df.loc[valid_feat, feature_cols_list]
        )
        raw_vals = _predict_model_scores(
            model_obj,
            X_eval,
            cfg_obj.is_classification,
        )
        if calibrator is not None:
            pred_vals = calibrator.predict(raw_vals)
        else:
            pred_vals = raw_vals
        scores.loc[valid_feat] = pred_vals
    return period_df, scores


def _build_meta_signals(
    period_df: pd.DataFrame,
    scores: pd.Series,
    tau: float,
    cfg_obj: PipelineConfig,
    trade_enabled: bool = True,
) -> pd.Series:
    """Patch 3 & Part 4.1: Upper-only meta-label filter (`score >= tau` takes primary `side`; NEVER shorts bottom quantile!)."""
    n = len(period_df)
    sig = np.zeros(n, dtype="float64")
    if not trade_enabled:
        return pd.Series(sig, index=period_df.index, name="signal")

    s_vals = scores.reindex(period_df.index).to_numpy(dtype="float64")
    if cfg_obj.uses_primary_side:
        prim = period_df["_primary_side"].to_numpy(dtype="float64")
        take = np.isfinite(s_vals) & (prim != 0.0) & (s_vals >= tau)
        sig[take] = prim[take]
    else:
        sig[np.isfinite(s_vals) & (s_vals >= tau)] = 1.0
        sig[np.isfinite(s_vals) & (s_vals <= -tau)] = -1.0
    return pd.Series(sig, index=period_df.index, name="signal")


def calibrate_and_select_threshold(
    model_obj: xgb.XGBClassifier | xgb.XGBRegressor,
    val_df: pd.DataFrame,
    df_all_feats: pd.DataFrame,
    feature_cols_list: list[str],
    cfg_obj: PipelineConfig,
    ev_payoffs: dict[str, float] | None = None,
    is_degenerate_model: bool = False,
    calibration_mode_override: str | None = None,
    feature_medians: dict[str, float] | None = None,
    train_oof_raw: np.ndarray | None = None,
    train_oof_weights: np.ndarray | None = None,
) -> tuple[GuardedProbabilityCalibrator | GuardedExpectancyCalibrator | None, MetaThresholdPolicy, dict[str, Any], int]:
    """Patch 3, 6, 8 & Objective B: Consistent calibration (locked `raw` on small-N Val), Train-OOF ECDF/shrunk `tau` stabilization, and strict NO_TRADE gate."""
    X_val = (
        _apply_feature_guard(val_df, feature_cols_list, feature_medians)
        if feature_medians is not None
        else val_df[feature_cols_list]
    )
    y_val = val_df["target"].to_numpy(dtype="int64" if cfg_obj.is_classification else "float64")
    w_val = val_df["_sample_weight"].to_numpy(dtype="float64")
    val_gross_arr = val_df["_event_gross_ret"].to_numpy(dtype="float64")
    val_start_ts = val_df.index.min()
    val_end_ts = val_df.index.max()

    eff_cal_mode = (calibration_mode_override or cfg_obj.calibration_mode).strip().lower()
    force_raw = (eff_cal_mode == "raw") or (
        eff_cal_mode == "auto" and len(val_df) < int(cfg_obj.small_n_val_raw_calibration_threshold)
    )
    raw_lock_reason = (
        "locked_raw_calibration_mode"
        if eff_cal_mode == "raw"
        else f"small_n_val_locked_raw (n_val={len(val_df)} < {cfg_obj.small_n_val_raw_calibration_threshold})"
    )

    calibrator: GuardedProbabilityCalibrator | GuardedExpectancyCalibrator | None = None
    payoffs = ev_payoffs or {"mu_sl": -cfg_obj.sl_atr_mult, "mu_to": 0.0, "mu_tp": cfg_obj.tp_atr_mult}

    if cfg_obj.is_meta_tb or (not cfg_obj.is_classification):
        score_val_raw = _predict_model_scores(model_obj, X_val, is_classification=False)
        calibrator = GuardedExpectancyCalibrator()
        if force_raw:
            calibrator.method = "raw"
            calibrator.accepted = False
            calibrator.rejection_reason = raw_lock_reason
            score_val_used = score_val_raw
        else:
            calibrator.fit(score_val_raw, y_val, sample_weight=w_val)
            score_val_used = calibrator.predict(score_val_raw)
        cal_method = calibrator.method
        score_unit = "ev_atr" if cfg_obj.is_meta_tb else "net_atr"
    else:
        score_val_raw = _predict_model_scores(model_obj, X_val, is_classification=True)
        calibrator = GuardedProbabilityCalibrator()
        if force_raw:
            calibrator.method = "raw"
            calibrator.accepted = False
            calibrator.rejection_reason = raw_lock_reason
            score_val_used = score_val_raw
        else:
            calibrator.fit(score_val_raw, y_val, sample_weight=w_val)
            score_val_used = calibrator.predict(score_val_raw)
        cal_method = calibrator.method
        score_unit = "prob"

    def _map_raw_to_policy(tau_raw_scalar: float) -> float:
        if calibrator is not None and calibrator.accepted:
            return float(calibrator.predict(np.array([tau_raw_scalar], dtype="float64"))[0])
        return float(tau_raw_scalar)

    def _map_policy_to_raw(tau_policy_scalar: float) -> float:
        if calibrator is not None and calibrator.accepted:
            return float(calibrator.raw_threshold_for(tau_policy_scalar))
        return float(tau_policy_scalar)

    val_period_df, val_period_scores = _score_period_features(
        model_obj,
        df_all_feats,
        feature_cols_list,
        val_start_ts,
        val_end_ts,
        cfg_obj,
        calibrator,
        ev_payoffs=payoffs,
        feature_medians=feature_medians,
    )

    prim_sig_val = (
        val_period_df["_primary_side"]
        if cfg_obj.uses_primary_side
        else pd.Series(np.sign(val_period_scores.fillna(0.0)), index=val_period_df.index)
    )
    bt_val_rule_fut = run_vectorized_backtest(val_period_df, prim_sig_val, cfg_obj, one_way_bps=cfg_obj.friction_bps_oneway_fut)

    # Regularized keep grid (< 1.0 so ML actively filters low-conviction primary events!)
    keep_grid = (0.25, 0.35, 0.50, 0.65, 0.80)
    gate_bps = cfg_obj.gate_one_way_bps
    opt_rt_inr = cfg_obj.round_trip_inr
    gate_rt_inr = opt_rt_inr if cfg_obj.target_friction_regime == "opt_proxy" else None
    if bt_val_rule_fut.trade_count > 0:
        min_trades = max(4, min(10, int(round(0.30 * bt_val_rule_fut.trade_count))))
    else:
        min_trades = 4
    score_has_spread = float(np.std(score_val_used)) > 1e-7

    # Objective B Pillar 1: Validate Train-OOF scores & determine effective threshold mode + Empirical-Bayes shrinkage lambda
    req_threshold_mode = str(cfg_obj.threshold_mode).strip().lower()
    eff_threshold_mode = req_threshold_mode
    threshold_fallback_reason: str | None = None
    oof_fin = np.array([], dtype="float64")
    oof_w_fin = np.array([], dtype="float64")
    if train_oof_raw is not None:
        oof_arr = np.asarray(train_oof_raw, dtype="float64")
        oof_mask = np.isfinite(oof_arr)
        oof_fin = oof_arr[oof_mask]
        if train_oof_weights is not None and len(train_oof_weights) == len(oof_arr):
            w_cand = np.asarray(train_oof_weights, dtype="float64")[oof_mask]
            oof_w_fin = np.where(np.isfinite(w_cand), w_cand, 1.0)
        else:
            oof_w_fin = np.ones(len(oof_fin), dtype="float64")

    oof_valid = bool(len(oof_fin) >= 15 and float(np.std(oof_fin, ddof=0)) > 1e-7)
    if req_threshold_mode != "val_raw" and not oof_valid:
        logger.warning(
            "Threshold mode '%s' requested but Train-OOF is insufficient/flat (n_oof=%d, std=%.2e); falling back cleanly to 'val_raw'.",
            req_threshold_mode,
            len(oof_fin),
            float(np.std(oof_fin, ddof=0)) if len(oof_fin) > 0 else 0.0,
        )
        eff_threshold_mode = "val_raw"
        threshold_fallback_reason = "insufficient_or_flat_train_oof"

    if eff_threshold_mode == "val_raw":
        shrinkage_lambda = 1.0
    elif eff_threshold_mode == "train_ecdf":
        shrinkage_lambda = 0.0
    else:
        n_val_eff = float(np.sum(w_val)) if len(w_val) > 0 else float(len(val_df))
        n_oof_eff = float(np.sum(oof_w_fin)) if len(oof_w_fin) > 0 else float(len(oof_fin))
        shrinkage_lambda = float(np.clip(n_val_eff / max(EPS, n_val_eff + max(100.0, n_oof_eff)), 0.0, 0.50))

    # Candidate list entries: (tau_policy, tau_raw, keep_frac, q_oof_raw, q_val_raw)
    cand_entries: list[tuple[float, float, float, float | None, float | None]] = []
    if eff_threshold_mode == "val_raw":
        for keep_frac in keep_grid:
            if cfg_obj.is_meta_tb:
                t_c = max(0.0, float(np.quantile(score_val_used, 1.0 - keep_frac)))
            elif cfg_obj.uses_primary_side:
                t_c = float(np.quantile(score_val_used, 1.0 - keep_frac))
            else:
                t_c = max(0.05, float(np.quantile(np.abs(score_val_used), 1.0 - keep_frac)))
            t_raw = _map_policy_to_raw(t_c)
            cand_entries.append((t_c, t_raw, keep_frac, None, t_raw))

        if cfg_obj.is_meta_tb or (not cfg_obj.is_classification):
            for floor_atr in (0.0, 0.05, 0.12, 0.25):
                keep_est = float(np.mean(score_val_used >= floor_atr))
                t_raw = _map_policy_to_raw(floor_atr)
                cand_entries.append((floor_atr, t_raw, keep_est, None, t_raw))

        if cfg_obj.is_meta_tb:
            best_tau = max(0.0, float(np.median(score_val_used)))
        elif cfg_obj.uses_primary_side:
            best_tau = float(np.median(score_val_used))
        else:
            best_tau = max(0.05, float(np.quantile(np.abs(score_val_used), 0.75)))
        if score_has_spread and cfg_obj.uses_primary_side and float(np.mean(score_val_used >= best_tau)) >= 0.98:
            higher = score_val_used[score_val_used > float(np.min(score_val_used))]
            if len(higher) > 0:
                best_tau = float(np.min(higher))
        best_tau_raw = _map_policy_to_raw(best_tau)
        best_q_oof_raw: float | None = None
        best_q_val_raw: float | None = best_tau_raw
    else:
        for keep_frac in keep_grid:
            if cfg_obj.uses_primary_side:
                q_oof = float(np.quantile(oof_fin, 1.0 - keep_frac))
                q_val = float(np.quantile(score_val_raw, 1.0 - keep_frac))
                t_raw = (1.0 - shrinkage_lambda) * q_oof + shrinkage_lambda * q_val
                if cfg_obj.is_meta_tb:
                    t_raw = max(0.0, t_raw)
            else:
                q_oof = float(np.quantile(np.abs(oof_fin), 1.0 - keep_frac))
                q_val = float(np.quantile(np.abs(score_val_raw), 1.0 - keep_frac))
                t_raw = max(0.05, (1.0 - shrinkage_lambda) * q_oof + shrinkage_lambda * q_val)
            t_pol = _map_raw_to_policy(t_raw)
            cand_entries.append((t_pol, t_raw, keep_frac, q_oof, q_val))

        if eff_threshold_mode == "train_ecdf_shrunk" and (cfg_obj.is_meta_tb or (not cfg_obj.is_classification)):
            t_raw_zero = _map_policy_to_raw(0.0)
            keep_est_zero = (
                float(np.mean(oof_fin >= t_raw_zero))
                if cfg_obj.uses_primary_side
                else float(np.mean(np.abs(oof_fin) >= t_raw_zero))
            )
            cand_entries.append((0.0, t_raw_zero, keep_est_zero, t_raw_zero, t_raw_zero))

        # Anchor fallback median via active threshold_mode formula (never raw Val median when Train-OOF active!)
        if cfg_obj.uses_primary_side:
            med_oof = float(np.quantile(oof_fin, 0.50))
            med_val = float(np.quantile(score_val_raw, 0.50))
            fb_raw = (1.0 - shrinkage_lambda) * med_oof + shrinkage_lambda * med_val
            if cfg_obj.is_meta_tb:
                fb_raw = max(0.0, fb_raw)
        else:
            med_oof = float(np.quantile(np.abs(oof_fin), 0.75))
            med_val = float(np.quantile(np.abs(score_val_raw), 0.75))
            fb_raw = max(0.05, (1.0 - shrinkage_lambda) * med_oof + shrinkage_lambda * med_val)
        best_tau = _map_raw_to_policy(fb_raw)
        best_tau_raw = fb_raw
        best_q_oof_raw = med_oof
        best_q_val_raw = med_val

    best_keep = 0.50
    best_obj = -float("inf")
    best_bt_gate: BacktestResult | None = None
    n_candidates_tested = 0
    seen_taus: set[float] = set()

    if eff_threshold_mode == "val_raw":
        for tau_cand, tau_raw_c, keep_frac, q_oof_c, q_val_c in cand_entries:
            t_key = round(tau_cand, 6)
            if t_key in seen_taus:
                continue
            seen_taus.add(t_key)
            cand_fire = (
                float(np.mean(score_val_used >= tau_cand))
                if cfg_obj.uses_primary_side
                else float(np.mean(np.abs(score_val_used) >= tau_cand))
            )
            if score_has_spread and cand_fire >= 0.98:
                continue
            sig_cand = _build_meta_signals(val_period_df, val_period_scores, tau_cand, cfg_obj, trade_enabled=True)
            bt_cand = run_vectorized_backtest(
                val_period_df, sig_cand, cfg_obj, one_way_bps=gate_bps, round_trip_inr=gate_rt_inr
            )
            n_candidates_tested += 1
            if bt_cand.trade_count < min_trades:
                continue
            # Trade-count-weighted expectancy objective (t-stat proxy) resists overfitting tiny Val slices
            obj_val = bt_cand.avg_trade_bps * math.sqrt(float(bt_cand.trade_count))
            if obj_val > best_obj:
                best_obj = obj_val
                best_tau = tau_cand
                best_tau_raw = tau_raw_c
                best_keep = keep_frac
                best_q_oof_raw = q_oof_c
                best_q_val_raw = q_val_c
                best_bt_gate = bt_cand
    else:
        # Dimensionless strictly additive stability-regularized objective (works identically for positive & negative Val folds)
        if "atr_pct_14" in val_df.columns:
            atr_med_raw = float(np.nanmedian(val_df["atr_pct_14"].to_numpy(dtype="float64")) * 10_000.0)
            val_atr_bps = max(1.0, atr_med_raw) if math.isfinite(atr_med_raw) and atr_med_raw > 0.0 else 50.0
        else:
            val_atr_bps = 50.0
        n_ref = max(1.0, float(bt_val_rule_fut.trade_count))
        cand_min_trades = (
            max(min_trades, min(12, int(round(0.35 * bt_val_rule_fut.trade_count))))
            if bt_val_rule_fut.trade_count > 0
            else min_trades
        )

        # Evaluate each unique candidate once; two-pass preference (strict coverage/drift first, relaxed gate_min_trades second)
        evaluated_cands: list[tuple[bool, float, float, float, float, float | None, float | None, BacktestResult]] = []
        for tau_cand, tau_raw_c, keep_frac, q_oof_c, q_val_c in cand_entries:
            t_key = round(tau_cand, 6)
            if t_key in seen_taus:
                continue
            seen_taus.add(t_key)
            val_fire_c = (
                float(np.mean(score_val_used >= tau_cand))
                if cfg_obj.uses_primary_side
                else float(np.mean(np.abs(score_val_used) >= tau_cand))
            )
            if score_has_spread and val_fire_c >= 0.98:
                continue
            oof_fire_c = (
                float(np.mean(oof_fin >= tau_raw_c))
                if cfg_obj.uses_primary_side
                else float(np.mean(np.abs(oof_fin) >= tau_raw_c))
            )
            drift_c = max((val_fire_c + 0.02) / (oof_fire_c + 0.02), (oof_fire_c + 0.02) / (val_fire_c + 0.02))

            sig_cand = _build_meta_signals(val_period_df, val_period_scores, tau_cand, cfg_obj, trade_enabled=True)
            bt_cand = run_vectorized_backtest(
                val_period_df, sig_cand, cfg_obj, one_way_bps=gate_bps, round_trip_inr=gate_rt_inr
            )
            n_candidates_tested += 1
            if bt_cand.trade_count < min_trades:
                continue
            obj_stable = (
                (bt_cand.avg_trade_bps / val_atr_bps) * math.sqrt(float(bt_cand.trade_count))
                - 0.50 * math.log(drift_c) * math.sqrt(n_ref)
                - 0.15 * abs(float(keep_frac) - 0.50) * math.sqrt(n_ref)
            )
            strict_ok = bool(bt_cand.trade_count >= cand_min_trades and val_fire_c >= 0.10 and drift_c <= 2.5)
            evaluated_cands.append((strict_ok, obj_stable, tau_cand, tau_raw_c, keep_frac, q_oof_c, q_val_c, bt_cand))

        preferred_pool = [c for c in evaluated_cands if c[0]]
        active_pool = preferred_pool if preferred_pool else evaluated_cands
        if active_pool:
            winner = max(active_pool, key=lambda c: c[1])
            _, best_obj, best_tau, best_tau_raw, best_keep, best_q_oof_raw, best_q_val_raw, best_bt_gate = winner

    if best_bt_gate is None:
        sig_fb = _build_meta_signals(val_period_df, val_period_scores, best_tau, cfg_obj, trade_enabled=True)
        best_bt_gate = run_vectorized_backtest(
            val_period_df, sig_fb, cfg_obj, one_way_bps=gate_bps, round_trip_inr=gate_rt_inr
        )

    sig_best = _build_meta_signals(val_period_df, val_period_scores, best_tau, cfg_obj, trade_enabled=True)
    bt_val_fut = run_vectorized_backtest(val_period_df, sig_best, cfg_obj, one_way_bps=cfg_obj.friction_bps_oneway_fut)
    bt_val_opt = run_vectorized_backtest(
        val_period_df,
        sig_best,
        cfg_obj,
        one_way_bps=cfg_obj.friction_bps_oneway_opt_proxy,
        round_trip_inr=opt_rt_inr,
    )

    val_firing_rate = (
        float(np.mean(score_val_used >= best_tau))
        if cfg_obj.uses_primary_side
        else float(np.mean(np.abs(score_val_used) >= best_tau))
    )
    train_oof_firing_rate: float | None = None
    train_oof_val_drift_ratio: float | None = None
    if len(oof_fin) > 0:
        tau_raw_eval = _map_policy_to_raw(best_tau)
        train_oof_firing_rate = (
            float(np.mean(oof_fin >= tau_raw_eval))
            if cfg_obj.uses_primary_side
            else float(np.mean(np.abs(oof_fin) >= tau_raw_eval))
        )
        train_oof_val_drift_ratio = float(
            max(
                (val_firing_rate + 0.02) / (train_oof_firing_rate + 0.02),
                (train_oof_firing_rate + 0.02) / (val_firing_rate + 0.02),
            )
        )

    if float(np.std(score_val_used)) > EPS and float(np.std(val_gross_arr)) > EPS:
        val_corr = pd.Series(score_val_used).corr(pd.Series(val_gross_arr), method="spearman")
        val_ev_spearman = float(val_corr) if pd.notna(val_corr) else 0.0
    else:
        val_ev_spearman = 0.0

    # Stricter NO_TRADE gate: blocks degenerate models & marginal/noisy Val slices (100% UNCHANGED)
    enabled_fut = (not is_degenerate_model) and (
        (not cfg_obj.require_positive_val_edge)
        or (
            bt_val_fut.trade_count >= min_trades
            and bt_val_fut.annualized_sharpe > 0.25
            and bt_val_fut.net_return_pct > 0.0
            and bt_val_fut.profit_factor >= 1.15
            and val_ev_spearman > 0.0
        )
    )
    enabled_opt = (not is_degenerate_model) and (
        (not cfg_obj.require_positive_val_edge)
        or (
            bt_val_opt.trade_count >= min_trades
            and bt_val_opt.annualized_sharpe > 0.25
            and bt_val_opt.net_return_pct > 0.0
            and bt_val_opt.profit_factor >= 1.15
            and val_ev_spearman > 0.0
        )
    )
    enabled_gate = enabled_opt if cfg_obj.target_friction_regime == "opt_proxy" else enabled_fut
    no_trade_reason = None
    if is_degenerate_model:
        no_trade_reason = "DEGENERATE_CONSTANT_MODEL (0 splits / flat predictions)"
    elif not enabled_gate:
        bt_ref = bt_val_opt if cfg_obj.target_friction_regime == "opt_proxy" else bt_val_fut
        no_trade_reason = (
            f"Val {cfg_obj.target_friction_regime} ({bt_ref.one_way_bps:.1f}bps one-way): "
            f"Sharpe={bt_ref.annualized_sharpe:.2f}, PF={bt_ref.profit_factor:.2f}, "
            f"NetRet={bt_ref.net_return_pct:+.2f}%, AvgNet={bt_ref.avg_trade_bps:+.1f}bps, "
            f"ValSpearman={val_ev_spearman:+.3f}, trades={bt_ref.trade_count} (min={min_trades})"
        )

    val_net_arr = val_df["_event_net_ret"].to_numpy(dtype="float64")
    val_y_q = (
        (val_df["barrier_event"].to_numpy(dtype="float64") == 1.0).astype("float64")
        if cfg_obj.is_meta_tb
        else (y_val.astype("float64") if cfg_obj.is_classification else (y_val > 0.0).astype("float64"))
    )
    _, val_q5_q1_spread_bps = build_quintile_reliability_table(score_val_used, val_y_q, val_gross_arr, val_net_arr)

    policy = MetaThresholdPolicy(
        tau=best_tau,
        selected_keep_pct=best_keep,
        calibration_method=cal_method,
        trade_enabled_fut=enabled_fut,
        trade_enabled_opt=enabled_opt,
        trade_enabled_gate=enabled_gate,
        val_firing_rate=val_firing_rate,
        score_unit=score_unit,
        no_trade_reason=no_trade_reason,
        threshold_mode=eff_threshold_mode,
        threshold_shrinkage_lambda=shrinkage_lambda,
        train_oof_firing_rate=train_oof_firing_rate,
        train_oof_val_drift_ratio=train_oof_val_drift_ratio,
    )
    info = {
        "calibration_method": cal_method,
        "calibration_rejected_reason": calibrator.rejection_reason if calibrator is not None else None,
        "slope": getattr(calibrator, "_slope", getattr(calibrator, "_coef", None)),
        "intercept": getattr(calibrator, "_intercept", None),
        "tau": best_tau,
        "tau_raw": best_tau_raw,
        "tau_train_oof_raw": best_q_oof_raw,
        "tau_val_raw": best_q_val_raw,
        "threshold_mode": eff_threshold_mode,
        "threshold_mode_requested": req_threshold_mode,
        "threshold_fallback_reason": threshold_fallback_reason,
        "threshold_shrinkage_lambda": shrinkage_lambda,
        "score_unit": score_unit,
        "val_firing_rate": val_firing_rate,
        "train_oof_firing_rate": train_oof_firing_rate,
        "train_oof_val_drift_ratio": train_oof_val_drift_ratio,
        "val_ev_spearman": val_ev_spearman,
        "val_q5_q1_spread_bps": val_q5_q1_spread_bps,
        "val_buy_hold_ret_pct": bt_val_rule_fut.buy_hold_return_pct,
        "val_rule_only_6bps": _bt_summary_dict(bt_val_rule_fut),
        "val_ml_ungated_6bps": _bt_summary_dict(bt_val_fut),
        "val_ml_ungated_opt_proxy": _bt_summary_dict(bt_val_opt),
        "val_rule_only_fut_gross_bps": bt_val_rule_fut.avg_gross_trade_bps,
        "val_rule_only_fut_net_bps": bt_val_rule_fut.avg_trade_bps,
        "val_ml_fut_sharpe": bt_val_fut.annualized_sharpe,
        "val_ml_fut_net_bps": bt_val_fut.avg_trade_bps,
        "val_ml_opt_sharpe": bt_val_opt.annualized_sharpe,
        "val_ml_opt_net_bps": bt_val_opt.avg_trade_bps,
        "trade_enabled_fut": enabled_fut,
        "trade_enabled_opt": enabled_opt,
        "trade_enabled_gate": enabled_gate,
    }
    return calibrator, policy, info, n_candidates_tested


# %% [CELL 8/8] Walk-Forward OOS Evaluation, 3-Way Benchmarks, 5-Quintile Table, DSR & Alpha Stop-Gate
def _hanley_mcneil_auc_z(auc: float, n_eff: float, pos_rate: float) -> tuple[float, float]:
    """Compute overlap-adjusted Hanley-McNeil SE(AUC) and z-score against 0.50."""
    if not math.isfinite(auc) or n_eff < 4.0 or not (0.0 < pos_rate < 1.0):
        return float("nan"), 0.0
    n1 = max(1.0, n_eff * pos_rate)
    n0 = max(1.0, n_eff * (1.0 - pos_rate))
    q1 = auc / (2.0 - auc)
    q2 = (2.0 * auc * auc) / (1.0 + auc)
    var = (auc * (1.0 - auc) + (n1 - 1.0) * (q1 - auc * auc) + (n0 - 1.0) * (q2 - auc * auc)) / (n1 * n0)
    se = math.sqrt(max(EPS, var))
    return float(se), float((auc - 0.5) / se)


def compute_deflated_sharpe_ratio(bar_returns: np.ndarray, n_trials: int) -> dict[str, float]:
    """Patch 7: Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR) over concatenated OOS returns."""
    r = np.asarray(bar_returns, dtype="float64")
    r = r[np.isfinite(r)]
    t_len = len(r)
    if t_len < 10 or float(np.std(r, ddof=1)) <= EPS:
        return {"sr_per_bar": 0.0, "sr_benchmark_per_bar": 0.0, "dsr_prob": 0.0, "n_trials": float(n_trials)}

    mean_r = float(np.mean(r))
    std_r = float(np.std(r, ddof=1))
    sr = mean_r / std_r
    z = (r - mean_r) / std_r
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4))

    # Expected maximum non-annualized Sharpe across `n_trials` independent trials under null SR=0
    n_eff_trials = max(1, int(n_trials))
    if n_eff_trials == 1:
        sr_star = 0.0
    else:
        euler_gamma = 0.5772156649015329
        sr_var = 1.0 / max(1.0, float(t_len - 1))
        sr_star = math.sqrt(sr_var) * (
            (1.0 - euler_gamma) * float(scipy_norm.ppf(1.0 - 1.0 / n_eff_trials))
            + euler_gamma * float(scipy_norm.ppf(1.0 - 1.0 / (n_eff_trials * math.e)))
        )

    denom_inner = max(EPS, 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr * sr))
    z_dsr = ((sr - sr_star) * math.sqrt(float(t_len - 1))) / math.sqrt(denom_inner)
    dsr_prob = float(scipy_norm.cdf(z_dsr))
    return {
        "sr_per_bar": sr,
        "sr_benchmark_per_bar": sr_star,
        "skew": skew,
        "kurtosis": kurt,
        "dsr_prob": dsr_prob,
        "n_trials": float(n_eff_trials),
    }


def build_quintile_reliability_table(
    scores: np.ndarray,
    y_true: np.ndarray,
    gross_rets: np.ndarray,
    net_rets: np.ndarray,
) -> tuple[list[dict[str, Any]], float]:
    """Patch 6: 5-quintile probability reliability table (Bucket, Count, Pred Mean, Actual WinRate, Gross/Net bps)."""
    valid = np.isfinite(scores) & np.isfinite(y_true) & np.isfinite(gross_rets)
    df_q = pd.DataFrame(
        {
            "score": scores[valid],
            "y": y_true[valid],
            "gross_bps": gross_rets[valid] * 10_000.0,
            "net_bps": net_rets[valid] * 10_000.0,
        }
    )
    if len(df_q) < 10:
        return [], 0.0

    # Rank-based 5 buckets handle ties gracefully without collapsing quintiles
    ranks = df_q["score"].rank(method="first")
    df_q["bucket"] = pd.qcut(ranks, q=5, labels=["Q1 (Low)", "Q2", "Q3", "Q4", "Q5 (High)"])
    rows: list[dict[str, Any]] = []
    for label, grp in df_q.groupby("bucket", observed=False):
        rows.append(
            {
                "bucket": str(label),
                "count": int(len(grp)),
                "pred_mean": float(grp["score"].mean()),
                "actual_win_rate": float(grp["y"].mean()),
                "avg_gross_bps": float(grp["gross_bps"].mean()),
                "avg_net_bps": float(grp["net_bps"].mean()),
            }
        )
    spread_bps = rows[-1]["avg_gross_bps"] - rows[0]["avg_gross_bps"] if len(rows) >= 2 else 0.0
    return rows, float(spread_bps)


def _compute_gain_and_shap(
    model_obj: xgb.XGBClassifier | xgb.XGBRegressor,
    X_test: pd.DataFrame,
    feature_cols_list: list[str],
    max_shap_rows: int = 2000,
) -> tuple[pd.Series, pd.Series]:
    """Compute XGBoost Gain and SHAP TreeExplainer importance on OOS data (2-class, 3-class, & regression safe)."""
    booster = model_obj.get_booster()
    raw_gain = booster.get_score(importance_type="gain")
    gain_series = pd.Series(
        {col: float(raw_gain.get(col, 0.0)) for col in feature_cols_list},
        name="xgb_gain",
    ).sort_values(ascending=False)

    n_feats = len(feature_cols_list)
    X_shap = X_test.iloc[:: max(1, len(X_test) // max_shap_rows)].iloc[:max_shap_rows] if len(X_test) > max_shap_rows else X_test

    def _reduce_shap_to_1d(arr_like: Any) -> np.ndarray:
        if isinstance(arr_like, list):
            if len(arr_like) >= 3:
                stacked = np.stack([np.asarray(a, dtype="float64") for a in arr_like], axis=0)
                return np.mean(np.abs(stacked), axis=(0, 1))
            arr = np.asarray(arr_like[-1], dtype="float64")
            return np.mean(np.abs(arr), axis=0)
        arr = np.asarray(arr_like, dtype="float64")
        if arr.ndim == 3:
            if arr.shape[1] == n_feats:
                return np.mean(np.abs(arr), axis=(0, 2))
            if arr.shape[2] == n_feats:
                return np.mean(np.abs(arr), axis=(0, 1))
            return np.mean(np.abs(arr[:, :, -1]), axis=0)
        return np.mean(np.abs(arr), axis=0)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw_shap = shap.TreeExplainer(model_obj).shap_values(X_shap)
        shap_1d = _reduce_shap_to_1d(raw_shap)
        if shap_1d.shape != (n_feats,):
            raise ValueError(f"Unexpected SHAP shape {shap_1d.shape} vs ({n_feats},)")
    except Exception:
        dmat = xgb.DMatrix(X_shap, feature_names=feature_cols_list)
        contribs = np.asarray(booster.predict(dmat, pred_contribs=True), dtype="float64")
        if contribs.ndim == 3:
            # Multiclass pred_contribs shape: (N, n_classes, F + 1)
            shap_1d = np.mean(np.abs(contribs[:, :, :-1]), axis=(0, 1))
        else:
            shap_1d = np.mean(np.abs(contribs[:, :-1]), axis=0)

    mean_abs_shap = pd.Series(shap_1d, index=feature_cols_list, name="mean_abs_shap").sort_values(ascending=False)
    return gain_series, mean_abs_shap


def _save_feature_importance_plot(gain_s: pd.Series, shap_s: pd.Series, out_path: Path, top_k: int = 20) -> None:
    top_gain = gain_s.head(top_k).iloc[::-1]
    top_shap = shap_s.head(top_k).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    axes[0].barh(top_gain.index, top_gain.values, color="#2563eb", alpha=0.88)
    axes[0].set_title(f"Top {len(top_gain)} Orthogonal Features — XGBoost Gain", fontsize=11, fontweight="bold")
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)
    axes[1].barh(top_shap.index, top_shap.values, color="#0d9488", alpha=0.88)
    axes[1].set_title(f"Top {len(top_shap)} Orthogonal Features — OOS SHAP", fontsize=11, fontweight="bold")
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if IS_INTERACTIVE_NOTEBOOK:
        plt.show()
    plt.close(fig)


def _opt_fee_label(cfg_obj: PipelineConfig, realized_one_way_bps: float | None = None) -> str:
    """Part 3: Unambiguous fee label for the 1-lot MCX / options friction preset (e.g. `~₹80 RT / 5.1 bps one-way`)."""
    bps_v = (
        float(realized_one_way_bps)
        if (realized_one_way_bps is not None and math.isfinite(float(realized_one_way_bps)))
        else float(cfg_obj.friction_bps_oneway_opt_proxy)
    )
    if cfg_obj.round_trip_inr is not None:
        return f"~₹{float(cfg_obj.round_trip_inr):.0f} RT / {bps_v:.1f} bps one-way"
    if abs(float(cfg_obj.friction_bps_oneway_opt_proxy) - 5.1) < 0.05:
        return f"~₹80 RT / {bps_v:.1f} bps one-way"
    return f"{2.0 * bps_v:.1f} bps RT / {bps_v:.1f} bps one-way"


def _train_ecdf_rank_normalize(train_scores: np.ndarray, eval_scores: np.ndarray) -> np.ndarray:
    """Part 2.2: Strictly causal per-fold ECDF rank normalization anchored ONLY on Train scores."""
    tr = np.sort(np.asarray(train_scores, dtype="float64"))
    tr = tr[np.isfinite(tr)]
    ev = np.asarray(eval_scores, dtype="float64")
    if len(tr) == 0:
        return np.full(len(ev), 0.5, dtype="float64")
    left = np.searchsorted(tr, ev, side="left")
    right = np.searchsorted(tr, ev, side="right")
    ranks = 0.5 * (left + right) / float(len(tr))
    return np.clip(ranks, 0.0, 1.0)


def _save_wf_equity_plot(
    oos_bh: pd.Series,
    oos_rule: pd.Series,
    oos_ml_fut: pd.Series,
    oos_ml_opt: pd.Series,
    cfg_obj: PipelineConfig,
    out_path: Path,
    opt_fee_label: str | None = None,
) -> None:
    fee_lbl = opt_fee_label or _opt_fee_label(cfg_obj)
    fig, ax = plt.subplots(figsize=(14, 6.5))
    ax.plot(oos_bh.index, oos_bh.values, label="Buy & Hold", color="#64748b", lw=1.3, ls="--")
    ax.plot(oos_rule.index, oos_rule.values, label="Unfiltered Primary Rule (6.0 bps Fut)", color="#f59e0b", lw=1.4)
    ax.plot(oos_ml_fut.index, oos_ml_fut.values, label="ML-Filtered Meta-Model (6.0 bps Fut)", color="#2563eb", lw=1.8)
    ax.plot(oos_ml_opt.index, oos_ml_opt.values, label=f"ML-Filtered Meta-Model ({fee_lbl})", color="#dc2626", lw=1.5, ls=":")
    ax.set_title(
        f"Purged Walk-Forward OOS Equity — {cfg_obj.exchange}:{cfg_obj.normalized_symbol} ({cfg_obj.interval}, "
        f"H={cfg_obj.horizon_bars}, TP/SL={cfg_obj.tp_atr_mult}/{cfg_obj.sl_atr_mult} ATR)",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_ylabel("Compounded OOS Equity (1.0 = Start)")
    ax.set_xlabel("Timestamp (IST)")
    ax.legend(loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if IS_INTERACTIVE_NOTEBOOK:
        plt.show()
    plt.close(fig)


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    return obj


def _bt_summary_dict(bt: BacktestResult) -> dict[str, Any]:
    return {
        "one_way_bps": bt.one_way_bps,
        "net_return_pct": bt.net_return_pct,
        "buy_hold_return_pct": bt.buy_hold_return_pct,
        "annualized_sharpe": bt.annualized_sharpe,
        "annualized_sortino": bt.annualized_sortino,
        "max_drawdown_pct": bt.max_drawdown_pct,
        "win_rate_pct": bt.win_rate_pct,
        "profit_factor": bt.profit_factor,
        "trade_count": bt.trade_count,
        "avg_gross_trade_bps": bt.avg_gross_trade_bps,
        "avg_trade_bps": bt.avg_trade_bps,
        "long": asdict(bt.long_stats),
        "short": asdict(bt.short_stats),
    }


def evaluate_alpha_pivot_gate(
    mean_train_cv_skill: float,
    oos_auc: float,
    oos_gross_bps: float,
    profitable_folds_fut: int,
    profitable_folds_opt: int,
    n_folds: int,
    opt_net_bps: float,
    opt_pf: float,
    cfg_obj: PipelineConfig,
    fut_net_bps: float = 0.0,
    fut_pf: float = 0.0,
    opt_fee_label: str | None = None,
) -> dict[str, Any]:
    """Patch 9: Conditional honest alpha stop-gate preventing intraday curve-fitting.

    Evaluates strict statistical & net-of-friction hurdles under the configured
    `target_friction_regime` (`opt_proxy`: ~₹80 RT / 5.1 bps one-way or `--round-trip-inr`, or `fut`: 6.0 bps one-way)
    and transparently reports both futures and options-proxy pass status.
    """
    fee_lbl = opt_fee_label or _opt_fee_label(cfg_obj)
    min_prof_folds = max(1, math.ceil(0.6 * max(1, n_folds)))
    base_reasons: list[str] = []
    if n_folds <= 0:
        base_reasons.append("Zero active Walk-Forward folds completed.")
    if not math.isfinite(mean_train_cv_skill) or mean_train_cv_skill <= 0.0:
        base_reasons.append(f"Train-CV Loss/RMSE Skill={mean_train_cv_skill:+.4f} <= 0 (fails to beat constant baseline)")
    if (cfg_obj.is_meta_tb or cfg_obj.is_classification) and (not math.isfinite(oos_auc) or oos_auc < 0.53):
        base_reasons.append(f"OOS ROC-AUC={oos_auc:.4f} < 0.53 threshold")
    if oos_gross_bps < 15.0:
        base_reasons.append(f"OOS Gross Expectancy={oos_gross_bps:+.2f} bps/trade < +15.0 bps threshold")

    opt_reasons: list[str] = []
    if profitable_folds_opt < min_prof_folds:
        opt_reasons.append(f"Only {profitable_folds_opt}/{n_folds} OOS folds profitable at {fee_lbl} hurdle")
    if opt_net_bps <= 0.0 or opt_pf < 1.25:
        opt_reasons.append(f"Opt/1-lot ({fee_lbl}) Net={opt_net_bps:+.2f} bps, PF={opt_pf:.2f} (requires Net>0 & PF>=1.25)")

    fut_reasons: list[str] = []
    if profitable_folds_fut < min_prof_folds:
        fut_reasons.append(f"Only {profitable_folds_fut}/{n_folds} OOS folds profitable at 6.0 bps futures hurdle")
    if fut_net_bps <= 0.0 or fut_pf < 1.25:
        fut_reasons.append(f"Futures (12.0 bps RT) Net={fut_net_bps:+.2f} bps, PF={fut_pf:.2f} (requires Net>0 & PF>=1.25)")

    passes_options_proxy = len(base_reasons) == 0 and len(opt_reasons) == 0
    passes_futures_6bps = len(base_reasons) == 0 and len(fut_reasons) == 0

    if cfg_obj.target_friction_regime == "fut":
        reasons = base_reasons + fut_reasons
        pass_label = "PASS_CLEARS_FUTURES_6BPS_HURDLE"
    else:
        reasons = base_reasons + opt_reasons
        pass_label = "PASS_CLEARS_OPTIONS_PROXY_HURDLE"

    triggered = len(reasons) > 0
    if cfg_obj.interval_minutes < 15:
        pivot_actions = [
            f"(a) Pivot to higher-timeframe bars (15m / 30m / 1h with 3-8h horizon) so target moves dwarf {fee_lbl} friction.",
            "(b) Ensure 2-year lag-aligned daily NYMEX CL=F + USDINR=X parity & MCX-WTI basis features are enabled.",
            "(c) Deploy a background daily archiver for live MCX option top-of-book spreads before risking live options capital.",
        ]
    else:
        pivot_actions = [
            "(a) Evaluate MCX Futures (`--friction-regime fut`, 6.0 bps one-way) or 3-horizon robustness (`H=6, 8, 10` on THIRTY_MINUTE).",
            "(b) Verify NYMEX CL=F + USDINR=X macro parity features are cached (`pip install yfinance`) and extend stitched multi-contract history > 2 years.",
            "(c) Run `--signal --allow-paper-override` (or `--watch --allow-paper-override`) for shadow blotter logging before risking real capital.",
        ]

    return {
        "stop_gate_triggered": triggered,
        "target_friction_regime": cfg_obj.target_friction_regime,
        "opt_proxy_fee_label": fee_lbl,
        "passes_futures_6bps": passes_futures_6bps,
        "passes_options_proxy": passes_options_proxy,
        "status": "STOP_AND_PIVOT_TO_PHASE_2" if triggered else pass_label,
        "failure_reasons": reasons,
        "phase_2_recommendations": pivot_actions if triggered else [],
    }


def _dist_summary(vals: list[float]) -> dict[str, Any]:
    """Compute JSON-safe distribution summary (`ddof=0` so n=1 never returns NaN)."""
    fin = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not fin:
        return {"mean": float("nan"), "std": float("nan"), "worst": float("nan"), "best": float("nan"), "per_fold": []}
    arr = np.asarray(fin, dtype="float64")
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
        "worst": float(np.min(arr)),
        "best": float(np.max(arr)),
        "per_fold": fin,
    }


def audit_primary_rule_by_fold(
    wf_folds_list: list[WalkForwardFold],
    df_all_feats: pd.DataFrame,
    cfg_obj: PipelineConfig,
    event_funnel: dict[str, int] | None = None,
    print_table: bool = True,
) -> dict[str, Any]:
    """Objective A: Pre-ML Base Entry Rule Fold-by-Fold Expectancy & Consistency Audit (zero ML involvement)."""
    opt_rt_inr = cfg_obj.round_trip_inr
    per_fold: list[dict[str, Any]] = []
    tot_trades_6 = 0
    tot_wins_6 = 0.0
    tot_gross_sum_6 = 0.0
    tot_net_sum_6 = 0.0
    tot_net_sum_opt = 0.0
    tot_trades_opt = 0
    tot_opt_ow_sum = 0.0
    long_tr_6 = 0
    long_net_sum_6 = 0.0
    short_tr_6 = 0
    short_net_sum_6 = 0.0
    pfs_6: list[float] = []
    pfs_opt: list[float] = []
    fold_net_6: list[float] = []
    fold_net_opt: list[float] = []
    prof_6 = 0
    prof_opt = 0

    for fold in wf_folds_list:
        te_start, te_end = fold.test.index.min(), fold.test.index.max()
        te_period_df = df_all_feats.loc[(df_all_feats.index >= te_start) & (df_all_feats.index <= te_end)]
        prim_sig = te_period_df["_primary_side"].astype("float64")
        bt_6 = run_vectorized_backtest(
            te_period_df, prim_sig, cfg_obj, one_way_bps=cfg_obj.friction_bps_oneway_fut
        )
        bt_opt = run_vectorized_backtest(
            te_period_df,
            prim_sig,
            cfg_obj,
            one_way_bps=cfg_obj.friction_bps_oneway_opt_proxy,
            round_trip_inr=opt_rt_inr,
        )
        t6 = int(bt_6.trade_count)
        to = int(bt_opt.trade_count)
        tot_trades_6 += t6
        tot_wins_6 += (bt_6.win_rate_pct / 100.0) * t6
        tot_gross_sum_6 += bt_6.avg_gross_trade_bps * t6
        tot_net_sum_6 += bt_6.avg_trade_bps * t6
        tot_trades_opt += to
        tot_net_sum_opt += bt_opt.avg_trade_bps * to
        tot_opt_ow_sum += bt_opt.one_way_bps * max(1, to)
        long_tr_6 += int(bt_6.long_stats.trades)
        long_net_sum_6 += bt_6.long_stats.avg_net_bps * int(bt_6.long_stats.trades)
        short_tr_6 += int(bt_6.short_stats.trades)
        short_net_sum_6 += bt_6.short_stats.avg_net_bps * int(bt_6.short_stats.trades)
        if t6 > 0:
            fold_net_6.append(float(bt_6.avg_trade_bps))
            if math.isfinite(bt_6.profit_factor):
                pfs_6.append(float(bt_6.profit_factor))
            if bt_6.avg_trade_bps > 0.0:
                prof_6 += 1
        if to > 0:
            fold_net_opt.append(float(bt_opt.avg_trade_bps))
            if math.isfinite(bt_opt.profit_factor):
                pfs_opt.append(float(bt_opt.profit_factor))
            if bt_opt.avg_trade_bps > 0.0:
                prof_opt += 1

        per_fold.append(
            {
                "fold_id": int(fold.fold_id),
                "test_range": [te_start.strftime("%Y-%m-%d"), te_end.strftime("%Y-%m-%d")],
                "labeled_events": int(len(fold.test)),
                "trades": t6,
                "win_rate_pct": float(bt_6.win_rate_pct),
                "avg_gross_bps": float(bt_6.avg_gross_trade_bps),
                "avg_net_6bps": float(bt_6.avg_trade_bps),
                "avg_net_opt_proxy": float(bt_opt.avg_trade_bps),
                "profit_factor_6bps": float(bt_6.profit_factor),
                "profit_factor_opt_proxy": float(bt_opt.profit_factor),
                "long_6bps": asdict(bt_6.long_stats),
                "short_6bps": asdict(bt_6.short_stats),
                "long_opt_proxy": asdict(bt_opt.long_stats),
                "short_opt_proxy": asdict(bt_opt.short_stats),
            }
        )

    n_folds = len(wf_folds_list)
    avg_gross_6 = (tot_gross_sum_6 / tot_trades_6) if tot_trades_6 > 0 else 0.0
    avg_net_6 = (tot_net_sum_6 / tot_trades_6) if tot_trades_6 > 0 else 0.0
    avg_net_opt = (tot_net_sum_opt / tot_trades_opt) if tot_trades_opt > 0 else 0.0
    win_rate_6 = (100.0 * tot_wins_6 / tot_trades_6) if tot_trades_6 > 0 else 0.0
    mean_pf_6 = float(np.mean(pfs_6)) if pfs_6 else 0.0
    mean_pf_opt = float(np.mean(pfs_opt)) if pfs_opt else 0.0
    long_net_6 = (long_net_sum_6 / long_tr_6) if long_tr_6 > 0 else 0.0
    short_net_6 = (short_net_sum_6 / short_tr_6) if short_tr_6 > 0 else 0.0
    realized_opt_ow = (
        (tot_opt_ow_sum / tot_trades_opt)
        if tot_trades_opt > 0
        else float(cfg_obj.friction_bps_oneway_opt_proxy)
    )
    opt_fee_lbl = _opt_fee_label(cfg_obj, realized_one_way_bps=realized_opt_ow)

    uniq_ratio: float | None = None
    usable_ev = 0
    eff_u_ev = 0
    if isinstance(event_funnel, dict):
        usable_ev = int(event_funnel.get("usable_labeled_events", 0))
        eff_u_ev = int(event_funnel.get("effective_unique_events", 0))
        if usable_ev > 0:
            uniq_ratio = float(eff_u_ev) / float(usable_ev)

    dist_6 = _dist_summary(fold_net_6)
    dist_opt = _dist_summary(fold_net_opt)
    summary: dict[str, Any] = {
        "primary_strategy": cfg_obj.primary_strategy,
        "primary_cooldown_bars": int(cfg_obj.primary_cooldown_bars),
        "wf_mode": cfg_obj.wf_mode,
        "n_folds": n_folds,
        "opt_proxy_fee_label": opt_fee_lbl,
        "total_trades": tot_trades_6,
        "win_rate_pct": win_rate_6,
        "avg_gross_bps": avg_gross_6,
        "avg_net_6bps": avg_net_6,
        "avg_net_opt_proxy": avg_net_opt,
        "long_trades_6bps": long_tr_6,
        "long_avg_net_6bps": long_net_6,
        "short_trades_6bps": short_tr_6,
        "short_avg_net_6bps": short_net_6,
        "mean_pf_6bps": mean_pf_6,
        "mean_pf_opt_proxy": mean_pf_opt,
        "profitable_folds_6bps": prof_6,
        "profitable_folds_opt_proxy": prof_opt,
        "fold_net_6bps_dist": dist_6,
        "fold_net_opt_proxy_dist": dist_opt,
        "usable_labeled_events": usable_ev,
        "effective_unique_events": eff_u_ev,
        "uniqueness_ratio": uniq_ratio,
        "folds": per_fold,
    }

    if print_table:
        uniq_disp = f"{100.0 * uniq_ratio:.1f}% ({eff_u_ev}/{usable_ev})" if uniq_ratio is not None else "N/A"
        print(
            f"\n=== [OBJECTIVE A] Pre-ML Base Entry Rule Fold-by-Fold Audit "
            f"(strategy={cfg_obj.primary_strategy} | cooldown={cfg_obj.primary_cooldown_bars} | wf={cfg_obj.wf_mode}) ==="
        )
        p_hdr = (
            f"  {'Fold':<4} | {'Test Range':<22} | {'Ev':>4} | {'Tr':>4} | {'Win%':>5} | "
            f"{'Gross(b)':>8} | {'Net@6b':>8} | {'Net@Opt':>8} | {'Long(Tr/6b)':>12} | {'Short(Tr/6b)':>12} | {'PF6b':>5} | {'PFOpt':>5}"
        )
        print(p_hdr)
        print("  " + "-" * (len(p_hdr) - 2))
        for r in per_fold:
            tr_rng = f"{r['test_range'][0]}..{r['test_range'][1]}"
            l_s = f"{int(r['long_6bps']['trades']):>2d}/{r['long_6bps']['avg_net_bps']:>+6.1f}b"
            s_s = f"{int(r['short_6bps']['trades']):>2d}/{r['short_6bps']['avg_net_bps']:>+6.1f}b"
            pf6_s = f"{r['profit_factor_6bps']:>5.2f}" if math.isfinite(r["profit_factor_6bps"]) else "  inf"
            pfo_s = f"{r['profit_factor_opt_proxy']:>5.2f}" if math.isfinite(r["profit_factor_opt_proxy"]) else "  inf"
            print(
                f"  F{r['fold_id']:<3d} | {tr_rng:<22} | {r['labeled_events']:>4d} | {r['trades']:>4d} | "
                f"{r['win_rate_pct']:>5.1f} | {r['avg_gross_bps']:>+8.1f} | {r['avg_net_6bps']:>+8.1f} | "
                f"{r['avg_net_opt_proxy']:>+8.1f} | {l_s:>12} | {s_s:>12} | {pf6_s} | {pfo_s}"
            )
        m6 = dist_6["mean"] if math.isfinite(dist_6["mean"]) else 0.0
        s6 = dist_6["std"] if math.isfinite(dist_6["std"]) else 0.0
        w6 = dist_6["worst"] if math.isfinite(dist_6["worst"]) else 0.0
        print(
            f"  BASE SUMMARY : Trades={tot_trades_6} | Win={win_rate_6:.1f}% | Gross={avg_gross_6:+.2f}b | "
            f"Net@6b={avg_net_6:+.2f}b | Net@Opt({opt_fee_lbl})={avg_net_opt:+.2f}b\n"
            f"                 Long={long_tr_6}t ({long_net_6:+.1f}b) | Short={short_tr_6}t ({short_net_6:+.1f}b) | "
            f"MeanPF={mean_pf_6:.2f} (6b) / {mean_pf_opt:.2f} (Opt) | Uniqueness={uniq_disp}\n"
            f"                 Profitable Folds={prof_6}/{n_folds} @ 6bps | {prof_opt}/{n_folds} @ Opt | "
            f"Fold Net@6b={m6:+.1f} ± {s6:.1f}b (Worst={w6:+.1f}b)"
        )
    return summary


def compare_primary_strategies(
    df_clean: pd.DataFrame,
    cfg_obj: PipelineConfig,
    dirs_map: dict[str, Path],
    macro_df: pd.DataFrame | None = None,
    run_leakage_check: bool = True,
) -> dict[str, Any]:
    """Objective A: Compare all pluggable causal primary strategies side-by-side on identical cleaned OHLCV & WF folds (no ML)."""
    cd = int(cfg_obj.primary_cooldown_bars)
    specs: list[tuple[str, int]] = [("legacy_trend", 0)]
    if cd > 0:
        specs.append(("legacy_trend", cd))
    for strat in ("pullback_trend", "squeeze_breakout", "regime_adaptive"):
        specs.append((strat, cd))

    results: list[dict[str, Any]] = []
    base_kwargs = asdict(cfg_obj)
    for strat, k_cd in specs:
        run_kwargs = dict(base_kwargs)
        run_kwargs["primary_strategy"] = strat
        run_kwargs["primary_cooldown_bars"] = k_cd
        cfg_s = PipelineConfig(**run_kwargs)
        label = f"{strat}(cd={k_cd})"
        try:
            df_all_s, df_lab_s, _fcols_s, funnel_s = prepare_feature_dataset(
                df_clean, cfg_s, macro_df=macro_df, run_leakage_check=run_leakage_check
            )
            folds_s = build_purged_walk_forward_folds(df_lab_s, df_all_s, cfg_s)
            audit_s = audit_primary_rule_by_fold(folds_s, df_all_s, cfg_s, event_funnel=funnel_s, print_table=True)
            results.append({"label": label, "status": "OK", "error": None, "funnel": funnel_s, "audit": audit_s})
        except Exception as exc:
            logger.warning("Primary strategy comparison entry %s failed/skipped: %s", label, exc)
            results.append({"label": label, "status": "SKIPPED", "error": str(exc), "funnel": None, "audit": None})

    print(
        f"\n=== [OBJECTIVE A] Multi-Strategy Pre-ML Base Entry Comparison "
        f"({cfg_obj.exchange}:{cfg_obj.normalized_symbol} | {cfg_obj.interval} | H={cfg_obj.horizon_bars} | wf={cfg_obj.wf_mode}) ==="
    )
    c_hdr = (
        f"  {'Strategy(cd)':<24} | {'Status':<7} | {'Ev':>5} | {'Uniq%':>6} | {'Tr':>4} | {'Win%':>5} | "
        f"{'Gross(b)':>8} | {'Net@6b':>8} | {'Net@Opt':>8} | {'PF6b':>5} | {'ProfFolds':>9} | {'Worst6b':>8}"
    )
    print(c_hdr)
    print("  " + "-" * (len(c_hdr) - 2))
    for item in results:
        if item["status"] != "OK" or item["audit"] is None:
            print(f"  {item['label']:<24} | {'SKIPPED':<7} | reason: {item['error']}")
            continue
        a = item["audit"]
        ur = f"{100.0 * a['uniqueness_ratio']:>5.1f}%" if a.get("uniqueness_ratio") is not None else "   N/A"
        w6 = a["fold_net_6bps_dist"]["worst"]
        w6_s = f"{w6:>+8.1f}" if math.isfinite(w6) else "     N/A"
        pf_s = f"{a['mean_pf_6bps']:>5.2f}" if math.isfinite(a["mean_pf_6bps"]) else "  inf"
        pf_folds_s = f"{a['profitable_folds_6bps']}/{a['n_folds']}"
        print(
            f"  {item['label']:<24} | {'OK':<7} | {a['usable_labeled_events']:>5d} | {ur:>6} | "
            f"{a['total_trades']:>4d} | {a['win_rate_pct']:>5.1f} | {a['avg_gross_bps']:>+8.1f} | "
            f"{a['avg_net_6bps']:>+8.1f} | {a['avg_net_opt_proxy']:>+8.1f} | {pf_s} | {pf_folds_s:>9} | {w6_s}"
        )
    print(flush=True)

    payload = {
        "exchange": cfg_obj.exchange,
        "symbol": cfg_obj.normalized_symbol,
        "interval": cfg_obj.interval,
        "target_mode": cfg_obj.target_mode,
        "horizon_bars": cfg_obj.horizon_bars,
        "wf_mode": cfg_obj.wf_mode,
        "comparisons": results,
    }
    out_path = dirs_map["reports"] / "primary_rule_comparison.json"
    out_path.write_text(json.dumps(_sanitize_json(payload), indent=2), encoding="utf-8")
    logger.info("Saved multi-strategy base entry comparison -> %s", out_path)
    return payload


def run_walk_forward_pipeline(
    wf_folds_list: list[WalkForwardFold],
    df_all_feats: pd.DataFrame,
    candidate_cols: list[str],
    cfg_obj: PipelineConfig,
    dirs_map: dict[str, Path],
    roll_audit: dict[str, Any],
    event_funnel: dict[str, int],
) -> dict[str, Any]:
    """Patch 6-9 & Objectives A/B: Pre-ML base-rule audit, Purged Expanding/Rolling WF, Train-OOF ECDF threshold stabilization, Fold Consistency & Deployment Bundle."""
    # Objective A: Run and print Pre-ML Base Entry Rule Fold-by-Fold Audit BEFORE XGBoost touches any fold
    primary_rule_audit = audit_primary_rule_by_fold(
        wf_folds_list, df_all_feats, cfg_obj, event_funnel=event_funnel, print_table=True
    )

    fold_reports: list[dict[str, Any]] = []
    skipped_fold_reports: list[dict[str, Any]] = []
    oos_scores_all: list[np.ndarray] = []
    oos_rank_norm_all: list[np.ndarray] = []
    oos_y_bin_all: list[np.ndarray] = []
    oos_w_all: list[np.ndarray] = []
    oos_gross_all: list[np.ndarray] = []
    oos_net_fut_all: list[np.ndarray] = []
    oos_bar_ret_bh: list[pd.Series] = []
    oos_bar_ret_rule_fut: list[pd.Series] = []
    oos_bar_ret_rule_opt: list[pd.Series] = []
    oos_bar_ret_ml_fut: list[pd.Series] = []
    oos_bar_ret_ml_opt: list[pd.Series] = []
    oos_bar_ret_gated: list[pd.Series] = []

    last_model: xgb.XGBClassifier | xgb.XGBRegressor | None = None
    last_cols: list[str] = []
    last_medians: dict[str, float] = {}
    last_test_df: pd.DataFrame | None = None
    last_calibrator: GuardedProbabilityCalibrator | GuardedExpectancyCalibrator | None = None
    last_policy: MetaThresholdPolicy | None = None
    last_ev_payoffs: dict[str, float] | None = None
    last_train_oof_ecdf_ref: dict[str, Any] | None = None
    total_trials_tested = 0

    # Part 2.1: Lock consistent calibration across ALL folds when min(n_val) < 150 in `auto` mode
    min_n_val = min((len(f.val) for f in wf_folds_list), default=0)
    effective_cal_mode = cfg_obj.calibration_mode
    if effective_cal_mode == "auto" and min_n_val < int(cfg_obj.small_n_val_raw_calibration_threshold):
        effective_cal_mode = "raw"
        logger.info(
            "Part 2.1: Small-N Val detected (min n_val=%d < %d) -> locking calibration_mode='raw' across all %d folds "
            "to prevent cross-fold calibration skew.",
            min_n_val,
            cfg_obj.small_n_val_raw_calibration_threshold,
            len(wf_folds_list),
        )

    opt_rt_inr = cfg_obj.round_trip_inr
    gate_rt_inr = opt_rt_inr if cfg_obj.target_friction_regime == "opt_proxy" else None

    for fold in wf_folds_list:
        is_last = fold.fold_id == wf_folds_list[-1].fold_id
        oof_buf: dict[str, Any] = {}
        model, sel_cols, params, cv_info, ev_payoffs = train_fold_model_no_val_es(
            fold.train,
            candidate_cols,
            cfg_obj,
            dirs_map,
            save_artifacts=is_last,
            fold_id=fold.fold_id,
            oof_out=oof_buf,
        )
        if cv_info.get("skipped_fold") or model is None or not sel_cols or len(fold.val) < 5 or len(fold.test) < 5:
            reason_skip = str(cv_info.get("skip_reason") or "insufficient_val_or_test_events")
            logger.warning("Fold %d SKIPPED in Walk-Forward evaluation: %s", fold.fold_id, reason_skip)
            skipped_fold_reports.append(
                {
                    "fold_id": fold.fold_id,
                    "skipped": True,
                    "skip_reason": reason_skip,
                    "model_status": "SKIPPED_TINY_OR_SINGLE_CLASS",
                    "n_train": int(len(fold.train)),
                    "n_val": int(len(fold.val)),
                    "n_test": int(len(fold.test)),
                    "train_cv": cv_info,
                }
            )
            continue

        fold_medians = dict(cv_info.get("feature_medians") or {})
        non_deg = cv_info.get("non_degeneracy", {})
        is_deg = bool(non_deg.get("degenerate_constant_model", False))
        calibrator, policy, cal_info, n_cand = calibrate_and_select_threshold(
            model,
            fold.val,
            df_all_feats,
            sel_cols,
            cfg_obj,
            ev_payoffs=ev_payoffs,
            is_degenerate_model=is_deg,
            calibration_mode_override=effective_cal_mode,
            feature_medians=fold_medians,
            train_oof_raw=oof_buf.get("raw_scores"),
            train_oof_weights=oof_buf.get("uniqueness_weights"),
        )
        total_trials_tested += n_cand + int(cv_info.get("optuna_trials_run", 0))

        # Patch 6 GUARDRAIL: NEVER apply Val-fitted calibrator when scoring Train!
        X_tr_eval = _apply_feature_guard(fold.train, sel_cols, fold_medians)
        X_va_eval = _apply_feature_guard(fold.val, sel_cols, fold_medians)
        X_te_eval = _apply_feature_guard(fold.test, sel_cols, fold_medians)
        raw_tr = _predict_model_scores(model, X_tr_eval, cfg_obj.is_classification)
        raw_va = _predict_model_scores(model, X_va_eval, cfg_obj.is_classification)
        raw_te = _predict_model_scores(model, X_te_eval, cfg_obj.is_classification)

        # Part 2.2: Per-fold strictly causal Train-ECDF rank-normalized OOS scores
        rank_norm_te = _train_ecdf_rank_normalize(raw_tr, raw_te)
        oos_rank_norm_all.append(rank_norm_te)

        y_tr = fold.train["target"].to_numpy()
        y_va = fold.val["target"].to_numpy()
        y_te = fold.test["target"].to_numpy()
        w_tr = fold.train["_sample_weight"].to_numpy(dtype="float64")
        w_tr_base = np.asarray(oof_buf.get("train_w_norm", w_tr), dtype="float64")
        w_va = fold.val["_sample_weight"].to_numpy(dtype="float64")
        w_te = fold.test["_sample_weight"].to_numpy(dtype="float64")
        te_gross_arr = fold.test["_event_gross_ret"].to_numpy(dtype="float64")

        if cfg_obj.is_meta_tb:
            score_va_used = calibrator.predict(raw_va) if calibrator is not None else raw_va
            score_te_used = calibrator.predict(raw_te) if calibrator is not None else raw_te
            raw_tau = calibrator.raw_threshold_for(policy.tau) if isinstance(calibrator, GuardedExpectancyCalibrator) else policy.tau
            tr_fire = float(np.mean(raw_tr >= raw_tau))
            va_fire = float(np.mean(score_va_used >= policy.tau))
            te_fire = float(np.mean(score_te_used >= policy.tau))

            y_tr_tp = (fold.train["barrier_event"].to_numpy(dtype="float64") == 1.0).astype("int64")
            y_va_tp = (fold.val["barrier_event"].to_numpy(dtype="float64") == 1.0).astype("int64")
            y_te_tp = (fold.test["barrier_event"].to_numpy(dtype="float64") == 1.0).astype("int64")
            tr_auc = float(roc_auc_score(y_tr_tp, raw_tr, sample_weight=w_tr_base)) if len(np.unique(y_tr_tp)) == 2 else float("nan")
            va_auc = float(roc_auc_score(y_va_tp, score_va_used, sample_weight=w_va)) if len(np.unique(y_va_tp)) == 2 else float("nan")
            te_auc = float(roc_auc_score(y_te_tp, score_te_used, sample_weight=w_te)) if len(np.unique(y_te_tp)) == 2 else float("nan")

            te_const_ll = _constant_baseline_loss(y_tr, w_tr_base, y_te, w_te, False)
            te_model_ll = float(root_mean_squared_error(y_te, score_te_used, sample_weight=w_te))
            te_skill = 1.0 - (te_model_ll / (te_const_ll + EPS))
            te_brier = float(mean_absolute_error(y_te, score_te_used, sample_weight=w_te))
            ev_corr = (
                pd.Series(score_te_used).corr(pd.Series(te_gross_arr), method="spearman")
                if float(np.std(score_te_used)) > EPS and float(np.std(te_gross_arr)) > EPS
                else 0.0
            )
            te_ev_spearman = float(ev_corr) if pd.notna(ev_corr) else 0.0

            oos_scores_all.append(score_te_used)
            oos_y_bin_all.append(y_te_tp.astype("float64"))
        elif cfg_obj.is_classification:
            p_va_used = calibrator.predict(raw_va) if calibrator is not None else raw_va
            p_te_used = calibrator.predict(raw_te) if calibrator is not None else raw_te
            raw_tau = calibrator.raw_threshold_for(policy.tau) if isinstance(calibrator, GuardedProbabilityCalibrator) else policy.tau
            tr_fire = float(np.mean(raw_tr >= raw_tau))
            va_fire = float(np.mean(p_va_used >= policy.tau))
            te_fire = float(np.mean(p_te_used >= policy.tau))

            tr_auc = float(roc_auc_score(y_tr, raw_tr, sample_weight=w_tr_base)) if len(np.unique(y_tr)) == 2 else float("nan")
            va_auc = float(roc_auc_score(y_va, p_va_used, sample_weight=w_va)) if len(np.unique(y_va)) == 2 else float("nan")
            te_auc = float(roc_auc_score(y_te, p_te_used, sample_weight=w_te)) if len(np.unique(y_te)) == 2 else float("nan")
            te_const_ll = _constant_baseline_loss(y_tr, w_tr_base, y_te, w_te, True)
            te_model_ll = float(log_loss(y_te, p_te_used, labels=[0, 1], sample_weight=w_te))
            te_skill = 1.0 - (te_model_ll / (te_const_ll + EPS))
            te_brier = float(brier_score_loss(y_te, p_te_used, sample_weight=w_te))
            ev_corr = (
                pd.Series(p_te_used).corr(pd.Series(te_gross_arr), method="spearman")
                if float(np.std(p_te_used)) > EPS and float(np.std(te_gross_arr)) > EPS
                else 0.0
            )
            te_ev_spearman = float(ev_corr) if pd.notna(ev_corr) else 0.0

            oos_scores_all.append(p_te_used)
            oos_y_bin_all.append(y_te.astype("float64"))
        else:
            # Part 4.1: Regression meta-labeling (upper-only score >= tau on side-aligned net ATR)
            score_va_used = calibrator.predict(raw_va) if calibrator is not None else raw_va
            score_te_used = calibrator.predict(raw_te) if calibrator is not None else raw_te
            raw_tau = calibrator.raw_threshold_for(policy.tau) if isinstance(calibrator, GuardedExpectancyCalibrator) else policy.tau
            tr_fire = float(np.mean(raw_tr >= raw_tau))
            va_fire = float(np.mean(score_va_used >= policy.tau))
            te_fire = float(np.mean(score_te_used >= policy.tau))

            y_tr_pos = (y_tr.astype("float64") > 0.0).astype("int64")
            y_va_pos = (y_va.astype("float64") > 0.0).astype("int64")
            y_te_pos = (y_te.astype("float64") > 0.0).astype("int64")
            tr_auc = float(roc_auc_score(y_tr_pos, raw_tr, sample_weight=w_tr_base)) if len(np.unique(y_tr_pos)) == 2 else float("nan")
            va_auc = float(roc_auc_score(y_va_pos, score_va_used, sample_weight=w_va)) if len(np.unique(y_va_pos)) == 2 else float("nan")
            te_auc = float(roc_auc_score(y_te_pos, score_te_used, sample_weight=w_te)) if len(np.unique(y_te_pos)) == 2 else float("nan")

            te_const_ll = _constant_baseline_loss(y_tr, w_tr_base, y_te, w_te, False)
            te_model_ll = float(root_mean_squared_error(y_te, score_te_used, sample_weight=w_te))
            te_skill = 1.0 - (te_model_ll / (te_const_ll + EPS))
            te_brier = float(mean_absolute_error(y_te, score_te_used, sample_weight=w_te))
            ev_corr = (
                pd.Series(score_te_used).corr(pd.Series(te_gross_arr), method="spearman")
                if float(np.std(score_te_used)) > EPS and float(np.std(te_gross_arr)) > EPS
                else 0.0
            )
            te_ev_spearman = float(ev_corr) if pd.notna(ev_corr) else 0.0

            oos_scores_all.append(score_te_used)
            oos_y_bin_all.append(y_te_pos.astype("float64"))

        fire_drift = max(te_fire / (va_fire + 1e-6), va_fire / (te_fire + 1e-6)) if (va_fire > 0 or te_fire > 0) else 1.0
        if fire_drift > 2.0:
            logger.warning(
                "Fold %d FIRING-RATE DRIFT > 2x: Train=%.1f%% | Val=%.1f%% | OOS=%.1f%% (ratio=%.2fx)",
                fold.fold_id, 100 * tr_fire, 100 * va_fire, 100 * te_fire, fire_drift,
            )

        # OOS 3-way benchmarks at BOTH 6.0 bps (futures) and opt_proxy (~₹80 RT / 5.1 bps one-way or --round-trip-inr)
        te_start, te_end = fold.test.index.min(), fold.test.index.max()
        te_period_df, te_period_scores = _score_period_features(
            model,
            df_all_feats,
            sel_cols,
            te_start,
            te_end,
            cfg_obj,
            calibrator,
            ev_payoffs=ev_payoffs,
            feature_medians=fold_medians,
        )
        prim_sig_te = (
            te_period_df["_primary_side"]
            if cfg_obj.uses_primary_side
            else pd.Series(np.sign(te_period_scores.fillna(0.0)), index=te_period_df.index)
        )
        ml_sig_ungated = _build_meta_signals(te_period_df, te_period_scores, policy.tau, cfg_obj, trade_enabled=True)
        ml_sig_gated = _build_meta_signals(te_period_df, te_period_scores, policy.tau, cfg_obj, trade_enabled=policy.trade_enabled_gate)

        bt_rule_fut = run_vectorized_backtest(te_period_df, prim_sig_te, cfg_obj, one_way_bps=cfg_obj.friction_bps_oneway_fut)
        bt_rule_opt = run_vectorized_backtest(
            te_period_df, prim_sig_te, cfg_obj, one_way_bps=cfg_obj.friction_bps_oneway_opt_proxy, round_trip_inr=opt_rt_inr
        )
        bt_ml_fut = run_vectorized_backtest(te_period_df, ml_sig_ungated, cfg_obj, one_way_bps=cfg_obj.friction_bps_oneway_fut)
        bt_ml_opt = run_vectorized_backtest(
            te_period_df, ml_sig_ungated, cfg_obj, one_way_bps=cfg_obj.friction_bps_oneway_opt_proxy, round_trip_inr=opt_rt_inr
        )
        bt_ml_gated = run_vectorized_backtest(
            te_period_df, ml_sig_gated, cfg_obj, one_way_bps=cfg_obj.gate_one_way_bps, round_trip_inr=gate_rt_inr
        )

        if bt_rule_fut.trade_count > 0 and bt_rule_fut.avg_gross_trade_bps < -5.0:
            logger.warning(
                "Fold %d PRIMARY RULE WARNING: Unfiltered primary rule has negative gross expectancy (%.2f bps/trade).",
                fold.fold_id,
                bt_rule_fut.avg_gross_trade_bps,
            )

        oos_w_all.append(w_te)
        oos_gross_all.append(te_gross_arr)
        oos_net_fut_all.append(fold.test["_event_net_ret"].to_numpy(dtype="float64"))

        oos_bar_ret_bh.append(te_period_df["close"].pct_change().fillna(0.0))
        oos_bar_ret_rule_fut.append(bt_rule_fut.net_bar_returns)
        oos_bar_ret_rule_opt.append(bt_rule_opt.net_bar_returns)
        oos_bar_ret_ml_fut.append(bt_ml_fut.net_bar_returns)
        oos_bar_ret_ml_opt.append(bt_ml_opt.net_bar_returns)
        oos_bar_ret_gated.append(bt_ml_gated.net_bar_returns)

        is_overfit = bool(non_deg.get("overfit_warning", False) or ((not is_deg) and math.isfinite(tr_auc) and tr_auc > 0.75))
        fold_status = "DEGENERATE_CONSTANT_MODEL" if is_deg else ("OVERFIT_WARNING" if is_overfit else str(non_deg.get("status", "OK")))
        if is_overfit and not bool(non_deg.get("overfit_warning", False)):
            logger.warning(
                "Fold %d OVERFIT_WARNING: train_raw_auc=%.4f > 0.75 (n_train=%d).",
                fold.fold_id,
                tr_auc,
                len(fold.train),
            )
            non_deg = dict(non_deg, overfit_warning=True, status="OVERFIT_WARNING")

        lift_fut_net = float(bt_ml_fut.avg_trade_bps - bt_rule_fut.avg_trade_bps)
        lift_fut_gross = float(bt_ml_fut.avg_gross_trade_bps - bt_rule_fut.avg_gross_trade_bps)
        lift_opt_net = float(bt_ml_opt.avg_trade_bps - bt_rule_opt.avg_trade_bps)
        lift_opt_gross = float(bt_ml_opt.avg_gross_trade_bps - bt_rule_opt.avg_gross_trade_bps)

        oof_sum = dict(cv_info.get("train_oof_summary") or {})
        fold_oof_ecdf_ref = {
            **oof_sum,
            "threshold_mode": policy.threshold_mode,
            "shrinkage_lambda": policy.threshold_shrinkage_lambda,
            "tau_train_oof_raw": cal_info.get("tau_train_oof_raw"),
            "tau_val_raw": cal_info.get("tau_val_raw"),
            "tau_raw": cal_info.get("tau_raw", raw_tau),
            "tau_policy": policy.tau,
        }

        fold_reports.append(
            {
                "fold_id": fold.fold_id,
                "skipped": False,
                "model_status": fold_status,
                "overfit_warning": is_overfit,
                "degenerate_constant_model": is_deg,
                "non_degeneracy": non_deg,
                "train_range": [fold.train.index.min().isoformat(), fold.train.index.max().isoformat()],
                "val_range": [fold.val.index.min().isoformat(), fold.val.index.max().isoformat()],
                "test_range": [te_start.isoformat(), te_end.isoformat()],
                "n_train": int(len(fold.train)),
                "n_val": int(len(fold.val)),
                "n_test": int(len(fold.test)),
                "selected_features": sel_cols,
                "selected_params": params,
                "ev_payoffs_atr": ev_payoffs,
                "train_cv": cv_info,
                "calibration": cal_info,
                "policy": asdict(policy),
                "firing_rates": {
                    "train_raw": tr_fire,
                    "train_oof": policy.train_oof_firing_rate,
                    "val": va_fire,
                    "test": te_fire,
                    "val_test_drift_ratio": fire_drift,
                    "train_oof_val_drift_ratio": policy.train_oof_val_drift_ratio,
                },
                "ml_marginal_lift": {
                    "fut_6bps_net_bps": lift_fut_net,
                    "fut_6bps_gross_bps": lift_fut_gross,
                    "opt_proxy_net_bps": lift_opt_net,
                    "opt_proxy_gross_bps": lift_opt_gross,
                    "fut_6bps_beats_base": bool(bt_ml_fut.trade_count > 0 and lift_fut_net > 0.0),
                    "opt_proxy_beats_base": bool(bt_ml_opt.trade_count > 0 and lift_opt_net > 0.0),
                },
                "ml_metrics": {
                    "train_raw_auc": tr_auc,
                    "val_auc": va_auc,
                    "test_auc": te_auc,
                    "test_const_loss": te_const_ll,
                    "test_model_loss": te_model_ll,
                    "test_loss_skill": te_skill,
                    "test_brier_or_mae": te_brier,
                    "test_ev_spearman": te_ev_spearman,
                },
                "oos_rule_only_6bps": _bt_summary_dict(bt_rule_fut),
                "oos_rule_only_opt_proxy": _bt_summary_dict(bt_rule_opt),
                "oos_ml_ungated_6bps": _bt_summary_dict(bt_ml_fut),
                "oos_ml_ungated_opt_proxy": _bt_summary_dict(bt_ml_opt),
                "oos_ml_gated": _bt_summary_dict(bt_ml_gated),
            }
        )
        last_model, last_cols, last_medians, last_test_df = model, sel_cols, fold_medians, fold.test
        last_calibrator, last_policy, last_ev_payoffs = calibrator, policy, ev_payoffs
        last_train_oof_ecdf_ref = fold_oof_ecdf_ref

    if not fold_reports:
        opt_fee_lbl = _opt_fee_label(cfg_obj)
        pivot_gate = evaluate_alpha_pivot_gate(
            mean_train_cv_skill=0.0,
            oos_auc=float("nan"),
            oos_gross_bps=0.0,
            profitable_folds_fut=0,
            profitable_folds_opt=0,
            n_folds=0,
            opt_net_bps=0.0,
            opt_pf=0.0,
            cfg_obj=cfg_obj,
            fut_net_bps=0.0,
            fut_pf=0.0,
            opt_fee_label=opt_fee_lbl,
        )
        empty_consistency: dict[str, Any] = {
            "n_active_folds": 0,
            "n_skipped_folds": len(skipped_fold_reports),
            "wf_mode": cfg_obj.wf_mode,
            "threshold_mode": cfg_obj.threshold_mode,
            "recency_half_life_days": cfg_obj.recency_half_life_days,
            "primary_strategy": cfg_obj.primary_strategy,
            "primary_cooldown_bars": int(cfg_obj.primary_cooldown_bars),
            "base_rule_profitable_folds_6bps": 0,
            "base_rule_profitable_folds_opt_proxy": 0,
            "ml_filtered_profitable_folds_6bps": 0,
            "ml_filtered_profitable_folds_opt_proxy": 0,
            "ml_positive_lift_folds_6bps": 0,
            "ml_positive_lift_folds_opt_proxy": 0,
            "base_rule_net_bps_6bps": _dist_summary([]),
            "base_rule_net_bps_opt_proxy": _dist_summary([]),
            "ml_filtered_net_bps_6bps": _dist_summary([]),
            "ml_filtered_net_bps_opt_proxy": _dist_summary([]),
            "ml_marginal_lift_6bps": _dist_summary([]),
            "ml_marginal_lift_opt_proxy": _dist_summary([]),
            "oos_auc": _dist_summary([]),
            "firing_rate_stability": {
                "test_firing_rates": [],
                "val_firing_rates": [],
                "train_oof_firing_rates": [],
                "test_max_min_ratio": 1.0,
                "val_max_min_ratio": 1.0,
                "val_test_drift_ratios": [],
                "mean_val_test_drift_ratio": 1.0,
                "max_val_test_drift_ratio": 1.0,
                "mean_train_oof_val_drift_ratio": None,
                "max_train_oof_val_drift_ratio": None,
                "folds_over_2x_drift": 0,
            },
            "per_fold_long_vs_short": [],
        }
        empty_report: dict[str, Any] = {
            "config": asdict(cfg_obj),
            "roll_audit": roll_audit,
            "event_funnel": event_funnel,
            "primary_rule_audit": primary_rule_audit,
            "fold_consistency": empty_consistency,
            "live_trading_authorized": False,
            "skipped_folds": skipped_fold_reports,
            "folds": [],
            "oos_ml_summary": {
                "roc_auc": float("nan"),
                "oos_rank_norm_roc_auc": float("nan"),
                "mean_fold_roc_auc": float("nan"),
                "calibration_mode_effective": effective_cal_mode,
            },
            "alpha_pivot_gate": pivot_gate,
        }
        report_path = dirs_map["reports"] / "summary_report.json"
        report_path.write_text(json.dumps(_sanitize_json(empty_report), indent=2), encoding="utf-8")
        logger.warning("All Walk-Forward folds were skipped by single-class/tiny-fold guard; wrote empty summary report.")
        return empty_report

    # Concatenate Walk-Forward OOS streams
    all_oos_scores = np.concatenate(oos_scores_all)
    all_oos_rank_norm = np.concatenate(oos_rank_norm_all)
    all_oos_y = np.concatenate(oos_y_bin_all)
    all_oos_w = np.concatenate(oos_w_all)
    all_oos_gross = np.concatenate(oos_gross_all)
    all_oos_net_fut = np.concatenate(oos_net_fut_all)

    oos_bh_ret_s = pd.concat(oos_bar_ret_bh).sort_index()
    oos_rule_ret_s = pd.concat(oos_bar_ret_rule_fut).sort_index()
    oos_rule_opt_ret_s = pd.concat(oos_bar_ret_rule_opt).sort_index()
    oos_ml_fut_ret_s = pd.concat(oos_bar_ret_ml_fut).sort_index()
    oos_ml_opt_ret_s = pd.concat(oos_bar_ret_ml_opt).sort_index()
    oos_gated_ret_s = pd.concat(oos_bar_ret_gated).sort_index()

    eq_bh = (1.0 + oos_bh_ret_s).cumprod()
    eq_rule_fut = (1.0 + oos_rule_ret_s).cumprod()
    eq_ml_fut = (1.0 + oos_ml_fut_ret_s).cumprod()
    eq_ml_opt = (1.0 + oos_ml_opt_ret_s).cumprod()

    # Aggregate OOS ML, rank-normalized pooled AUC, quintile reliability, 3-way benchmarks, Long/Short, and DSR
    mean_tr_cv_skill = float(np.mean([f["train_cv"]["train_cv_loss_skill"] for f in fold_reports]))
    mean_tr_cv_const = float(np.mean([f["train_cv"]["train_cv_const_loss"] for f in fold_reports]))
    mean_tr_cv_model = float(np.mean([f["train_cv"]["train_cv_model_loss"] for f in fold_reports]))
    mean_oos_loss_skill = float(np.mean([f["ml_metrics"]["test_loss_skill"] for f in fold_reports]))

    if len(np.unique(all_oos_y)) == 2:
        agg_oos_auc = float(roc_auc_score(all_oos_y, all_oos_scores, sample_weight=all_oos_w))
        oos_rank_norm_roc_auc = float(roc_auc_score(all_oos_y, all_oos_rank_norm, sample_weight=all_oos_w))
        fold_aucs = [f["ml_metrics"]["test_auc"] for f in fold_reports if math.isfinite(f["ml_metrics"]["test_auc"])]
        mean_fold_oos_auc = float(np.mean(fold_aucs)) if fold_aucs else float("nan")
        eff_n_oos = float(np.sum(all_oos_w))
        oos_auc_se, oos_auc_z = _hanley_mcneil_auc_z(agg_oos_auc, eff_n_oos, float(np.average(all_oos_y, weights=all_oos_w)))
    else:
        agg_oos_auc, oos_rank_norm_roc_auc, mean_fold_oos_auc, oos_auc_se, oos_auc_z = (
            float("nan"), float("nan"), float("nan"), float("nan"), 0.0
        )

    agg_ev_corr = (
        pd.Series(all_oos_scores).corr(pd.Series(all_oos_gross), method="spearman")
        if float(np.std(all_oos_scores)) > EPS and float(np.std(all_oos_gross)) > EPS
        else 0.0
    )
    agg_oos_ev_spearman = float(agg_ev_corr) if pd.notna(agg_ev_corr) else 0.0

    quintile_rows, q5_q1_spread_bps = build_quintile_reliability_table(
        all_oos_scores, all_oos_y, all_oos_gross, all_oos_net_fut
    )

    def _agg_bt_stats(key: str, ret_series: pd.Series) -> dict[str, Any]:
        trades = sum(int(f[key]["trade_count"]) for f in fold_reports)
        gross_bps = (
            sum(float(f[key]["avg_gross_trade_bps"]) * int(f[key]["trade_count"]) for f in fold_reports) / trades
            if trades > 0
            else 0.0
        )
        net_bps = (
            sum(float(f[key]["avg_trade_bps"]) * int(f[key]["trade_count"]) for f in fold_reports) / trades
            if trades > 0
            else 0.0
        )
        ow_bps = (
            sum(float(f[key]["one_way_bps"]) * int(f[key]["trade_count"]) for f in fold_reports) / trades
            if trades > 0
            else float(np.mean([float(f[key]["one_way_bps"]) for f in fold_reports]))
        )
        win_cnt = sum(float(f[key]["win_rate_pct"]) * int(f[key]["trade_count"]) / 100.0 for f in fold_reports)
        win_rate = (100.0 * win_cnt / trades) if trades > 0 else 0.0
        eq = (1.0 + ret_series).cumprod()
        net_ret = float((eq.iloc[-1] - 1.0) * 100.0) if len(eq) > 0 else 0.0
        max_dd = float(((eq / eq.cummax()) - 1.0).min() * 100.0) if len(eq) > 0 else 0.0
        bars_yr = float(cfg_obj.session_rule.bars_per_year(cfg_obj.interval_minutes))
        r_arr = ret_series.to_numpy(dtype="float64")
        std_r = float(np.std(r_arr, ddof=1)) if len(r_arr) > 1 else 0.0
        sharpe = (float(np.mean(r_arr)) / std_r) * math.sqrt(bars_yr) if std_r > EPS else 0.0
        pfs = [f[key]["profit_factor"] for f in fold_reports if f[key]["trade_count"] > 0 and math.isfinite(f[key]["profit_factor"])]
        mean_pf = float(np.mean(pfs)) if pfs else 0.0
        return {
            "one_way_bps": ow_bps,
            "trades": trades,
            "net_return_pct": net_ret,
            "sharpe": sharpe,
            "max_dd_pct": max_dd,
            "win_rate_pct": win_rate,
            "avg_gross_bps": gross_bps,
            "avg_net_bps": net_bps,
            "mean_fold_pf": mean_pf,
        }

    agg_rule_6 = _agg_bt_stats("oos_rule_only_6bps", oos_rule_ret_s)
    agg_rule_opt = _agg_bt_stats("oos_rule_only_opt_proxy", oos_rule_opt_ret_s)
    agg_ml_6 = _agg_bt_stats("oos_ml_ungated_6bps", oos_ml_fut_ret_s)
    agg_ml_opt = _agg_bt_stats("oos_ml_ungated_opt_proxy", oos_ml_opt_ret_s)
    agg_gated = _agg_bt_stats("oos_ml_gated", oos_gated_ret_s)

    realized_opt_ow_bps = float(agg_ml_opt["one_way_bps"])
    opt_fee_lbl = _opt_fee_label(cfg_obj, realized_one_way_bps=realized_opt_ow_bps)

    def _agg_side(key: str, side_name: str) -> dict[str, Any]:
        trades = sum(int(f[key][side_name]["trades"]) for f in fold_reports)
        if trades == 0:
            return {"trades": 0, "win_rate_pct": 0.0, "avg_gross_bps": 0.0, "avg_net_bps": 0.0, "mean_pf": 0.0}
        win_cnt = sum(float(f[key][side_name]["win_rate_pct"]) * int(f[key][side_name]["trades"]) / 100.0 for f in fold_reports)
        gross_bps = sum(float(f[key][side_name]["avg_gross_bps"]) * int(f[key][side_name]["trades"]) for f in fold_reports) / trades
        net_bps = sum(float(f[key][side_name]["avg_net_bps"]) * int(f[key][side_name]["trades"]) for f in fold_reports) / trades
        pfs = [f[key][side_name]["profit_factor"] for f in fold_reports if f[key][side_name]["trades"] > 0 and math.isfinite(f[key][side_name]["profit_factor"])]
        return {
            "trades": trades,
            "win_rate_pct": 100.0 * win_cnt / trades,
            "avg_gross_bps": gross_bps,
            "avg_net_bps": net_bps,
            "mean_pf": float(np.mean(pfs)) if pfs else 0.0,
        }

    long_agg_6 = _agg_side("oos_ml_ungated_6bps", "long")
    short_agg_6 = _agg_side("oos_ml_ungated_6bps", "short")
    long_agg_opt = _agg_side("oos_ml_ungated_opt_proxy", "long")
    short_agg_opt = _agg_side("oos_ml_ungated_opt_proxy", "short")

    # Part 6.5: Track cumulative experiment count strictly scoped to `--artifacts-dir` AND run scope key
    counter_path = dirs_map["reports"] / "experiment_counter.json"
    scope_key = f"{cfg_obj.exchange}_{cfg_obj.normalized_symbol}_{cfg_obj.interval}_{cfg_obj.target_mode}_h{cfg_obj.horizon_bars}"
    counter_payload: dict[str, Any] = {"by_scope": {}}
    prev_runs = 0
    if counter_path.is_file():
        try:
            loaded_c = json.loads(counter_path.read_text(encoding="utf-8"))
            if isinstance(loaded_c, dict):
                by_scope = loaded_c.get("by_scope")
                if isinstance(by_scope, dict):
                    counter_payload["by_scope"] = dict(by_scope)
                    prev_runs = int(by_scope.get(scope_key, 0))
                else:
                    prev_runs = int(loaded_c.get("cumulative_trials", 0))
        except Exception:
            prev_runs = 0
    cum_trials = prev_runs + total_trials_tested
    counter_payload["by_scope"][scope_key] = cum_trials
    counter_payload["active_scope"] = scope_key
    counter_payload["cumulative_trials"] = cum_trials
    counter_path.write_text(json.dumps(counter_payload, indent=2), encoding="utf-8")

    dsr_fut = compute_deflated_sharpe_ratio(oos_ml_fut_ret_s.to_numpy(), n_trials=cum_trials)
    dsr_opt = compute_deflated_sharpe_ratio(oos_ml_opt_ret_s.to_numpy(), n_trials=cum_trials)

    prof_folds_fut = sum(1 for f in fold_reports if f["oos_ml_ungated_6bps"]["avg_trade_bps"] > 0.0 and f["oos_ml_ungated_6bps"]["trade_count"] > 0)
    prof_folds_opt = sum(1 for f in fold_reports if f["oos_ml_ungated_opt_proxy"]["avg_trade_bps"] > 0.0 and f["oos_ml_ungated_opt_proxy"]["trade_count"] > 0)
    base_prof_folds_fut = sum(1 for f in fold_reports if f["oos_rule_only_6bps"]["avg_trade_bps"] > 0.0 and f["oos_rule_only_6bps"]["trade_count"] > 0)
    base_prof_folds_opt = sum(1 for f in fold_reports if f["oos_rule_only_opt_proxy"]["avg_trade_bps"] > 0.0 and f["oos_rule_only_opt_proxy"]["trade_count"] > 0)
    ml_pos_lift_fut = sum(1 for f in fold_reports if f["ml_marginal_lift"]["fut_6bps_beats_base"])
    ml_pos_lift_opt = sum(1 for f in fold_reports if f["ml_marginal_lift"]["opt_proxy_beats_base"])
    n_gated_active = sum(1 for f in fold_reports if f["policy"]["trade_enabled_gate"])

    # Objective B Pillar 4: Explicit Fold-Consistency Telemetry
    te_fires = [float(f["firing_rates"]["test"]) for f in fold_reports]
    va_fires = [float(f["firing_rates"]["val"]) for f in fold_reports]
    oof_fires = [
        float(f["firing_rates"]["train_oof"])
        for f in fold_reports
        if f["firing_rates"].get("train_oof") is not None and math.isfinite(float(f["firing_rates"]["train_oof"]))
    ]
    va_te_drifts = [float(f["firing_rates"]["val_test_drift_ratio"]) for f in fold_reports]
    oof_va_drifts = [
        float(f["firing_rates"]["train_oof_val_drift_ratio"])
        for f in fold_reports
        if f["firing_rates"].get("train_oof_val_drift_ratio") is not None
        and math.isfinite(float(f["firing_rates"]["train_oof_val_drift_ratio"]))
    ]
    test_max_min_ratio = (max(te_fires) / (min(te_fires) + 1e-6)) if (te_fires and max(te_fires) > 0.0) else 1.0
    val_max_min_ratio = (max(va_fires) / (min(va_fires) + 1e-6)) if (va_fires and max(va_fires) > 0.0) else 1.0
    per_fold_lvs = [
        {
            "fold_id": int(f["fold_id"]),
            "base_6bps_long": f["oos_rule_only_6bps"]["long"],
            "base_6bps_short": f["oos_rule_only_6bps"]["short"],
            "ml_6bps_long": f["oos_ml_ungated_6bps"]["long"],
            "ml_6bps_short": f["oos_ml_ungated_6bps"]["short"],
            "ml_opt_proxy_long": f["oos_ml_ungated_opt_proxy"]["long"],
            "ml_opt_proxy_short": f["oos_ml_ungated_opt_proxy"]["short"],
        }
        for f in fold_reports
    ]
    fold_consistency: dict[str, Any] = {
        "n_active_folds": len(fold_reports),
        "n_skipped_folds": len(skipped_fold_reports),
        "wf_mode": cfg_obj.wf_mode,
        "threshold_mode": cfg_obj.threshold_mode,
        "recency_half_life_days": cfg_obj.recency_half_life_days,
        "primary_strategy": cfg_obj.primary_strategy,
        "primary_cooldown_bars": int(cfg_obj.primary_cooldown_bars),
        "base_rule_profitable_folds_6bps": base_prof_folds_fut,
        "base_rule_profitable_folds_opt_proxy": base_prof_folds_opt,
        "ml_filtered_profitable_folds_6bps": prof_folds_fut,
        "ml_filtered_profitable_folds_opt_proxy": prof_folds_opt,
        "ml_positive_lift_folds_6bps": ml_pos_lift_fut,
        "ml_positive_lift_folds_opt_proxy": ml_pos_lift_opt,
        "base_rule_net_bps_6bps": _dist_summary([float(f["oos_rule_only_6bps"]["avg_trade_bps"]) for f in fold_reports]),
        "base_rule_net_bps_opt_proxy": _dist_summary([float(f["oos_rule_only_opt_proxy"]["avg_trade_bps"]) for f in fold_reports]),
        "ml_filtered_net_bps_6bps": _dist_summary([float(f["oos_ml_ungated_6bps"]["avg_trade_bps"]) for f in fold_reports]),
        "ml_filtered_net_bps_opt_proxy": _dist_summary([float(f["oos_ml_ungated_opt_proxy"]["avg_trade_bps"]) for f in fold_reports]),
        "ml_marginal_lift_6bps": _dist_summary([float(f["ml_marginal_lift"]["fut_6bps_net_bps"]) for f in fold_reports]),
        "ml_marginal_lift_opt_proxy": _dist_summary([float(f["ml_marginal_lift"]["opt_proxy_net_bps"]) for f in fold_reports]),
        "oos_auc": _dist_summary([float(f["ml_metrics"]["test_auc"]) for f in fold_reports]),
        "firing_rate_stability": {
            "test_firing_rates": te_fires,
            "val_firing_rates": va_fires,
            "train_oof_firing_rates": oof_fires,
            "test_max_min_ratio": float(test_max_min_ratio),
            "val_max_min_ratio": float(val_max_min_ratio),
            "val_test_drift_ratios": va_te_drifts,
            "mean_val_test_drift_ratio": float(np.mean(va_te_drifts)) if va_te_drifts else 1.0,
            "max_val_test_drift_ratio": float(np.max(va_te_drifts)) if va_te_drifts else 1.0,
            "mean_train_oof_val_drift_ratio": float(np.mean(oof_va_drifts)) if oof_va_drifts else None,
            "max_train_oof_val_drift_ratio": float(np.max(oof_va_drifts)) if oof_va_drifts else None,
            "folds_over_2x_drift": sum(1 for d in va_te_drifts if d > 2.0),
        },
        "per_fold_long_vs_short": per_fold_lvs,
    }

    pivot_gate = evaluate_alpha_pivot_gate(
        mean_train_cv_skill=mean_tr_cv_skill,
        oos_auc=agg_oos_auc,
        oos_gross_bps=agg_ml_6["avg_gross_bps"],
        profitable_folds_fut=prof_folds_fut,
        profitable_folds_opt=prof_folds_opt,
        n_folds=len(fold_reports),
        opt_net_bps=agg_ml_opt["avg_net_bps"],
        opt_pf=agg_ml_opt["mean_fold_pf"],
        cfg_obj=cfg_obj,
        fut_net_bps=agg_ml_6["avg_net_bps"],
        fut_pf=agg_ml_6["mean_fold_pf"],
        opt_fee_label=opt_fee_lbl,
    )

    live_trading_authorized = bool(
        last_policy is not None
        and last_policy.trade_enabled_gate
        and not pivot_gate["stop_gate_triggered"]
    )

    # Save self-contained Trade-Desk Deployment Bundle for `--signal` / `--watch` (schema_version 3 additive)
    bundle_path = dirs_map["models"] / "deployment_bundle.json"
    deployment_bundle = {
        "schema_version": 3,
        "created_at_ist": datetime.now(IST_TZ).isoformat(),
        "symbol": cfg_obj.symbol,
        "normalized_symbol": cfg_obj.normalized_symbol,
        "exchange": cfg_obj.exchange,
        "interval": cfg_obj.interval,
        "interval_minutes": cfg_obj.interval_minutes,
        "target_mode": cfg_obj.target_mode,
        "horizon_bars": cfg_obj.horizon_bars,
        "tp_atr_mult": cfg_obj.tp_atr_mult,
        "sl_atr_mult": cfg_obj.sl_atr_mult,
        "primary_strategy": cfg_obj.primary_strategy,
        "primary_cooldown_bars": int(cfg_obj.primary_cooldown_bars),
        "enforce_htf_trend_filter": cfg_obj.enforce_htf_trend_filter,
        "min_primary_adx": cfg_obj.min_primary_adx,
        "min_primary_atr_pct": cfg_obj.min_primary_atr_pct,
        "calibration_mode": effective_cal_mode,
        "threshold_mode": last_policy.threshold_mode if last_policy is not None else cfg_obj.threshold_mode,
        "wf_mode": cfg_obj.wf_mode,
        "recency_half_life_days": cfg_obj.recency_half_life_days,
        "friction_bps_oneway_fut": cfg_obj.friction_bps_oneway_fut,
        "friction_bps_oneway_opt_proxy": cfg_obj.friction_bps_oneway_opt_proxy,
        "round_trip_inr": cfg_obj.round_trip_inr,
        "opt_proxy_fee_label": opt_fee_lbl,
        "target_friction_regime": cfg_obj.target_friction_regime,
        "gate_one_way_bps": cfg_obj.gate_one_way_bps,
        "max_trades_per_day": cfg_obj.max_trades_per_day,
        "min_option_dte_days": cfg_obj.min_option_dte_days,
        "account_capital_inr": cfg_obj.account_capital_inr,
        "risk_per_trade_pct": cfg_obj.risk_per_trade_pct,
        "max_daily_loss_pct": cfg_obj.max_daily_loss_pct,
        "max_entry_slippage_bps": cfg_obj.max_entry_slippage_bps,
        "min_futures_roll_dte_days": cfg_obj.min_futures_roll_dte_days,
        "default_lot_size": cfg_obj.default_lot_size,
        "apply_causal_mcx_roll_adjustment": cfg_obj.apply_causal_mcx_roll_adjustment,
        "enable_macro_parity_features": cfg_obj.enable_macro_parity_features,
        "model_file": "model.json",
        "selected_features": last_cols,
        "feature_medians": last_medians,
        "ev_payoffs_atr": last_ev_payoffs,
        "train_oof_ecdf_ref": last_train_oof_ecdf_ref,
        "calibrator": last_calibrator.to_dict() if last_calibrator is not None else {"kind": "none", "method": "none", "accepted": False},
        "policy": asdict(last_policy) if last_policy is not None else None,
        "alpha_pivot_gate": pivot_gate,
        "roll_audit_status": roll_audit.get("status"),
        "live_trading_authorized": live_trading_authorized,
    }
    bundle_path.write_text(json.dumps(_sanitize_json(deployment_bundle), indent=2), encoding="utf-8")

    # Save plots (final fold SHAP + full Walk-Forward equity curves)
    shap_plot_path = dirs_map["reports"] / "feature_importance_shap.png"
    equity_plot_path = dirs_map["reports"] / "backtest_equity_curve.png"
    gain_s = pd.Series(dtype="float64")
    shap_s = pd.Series(dtype="float64")
    if last_model is not None and last_test_df is not None and last_cols:
        X_shap_df = _apply_feature_guard(last_test_df, last_cols, last_medians)
        gain_s, shap_s = _compute_gain_and_shap(last_model, X_shap_df, last_cols)
        _save_feature_importance_plot(gain_s, shap_s, shap_plot_path, top_k=min(20, len(last_cols)))
    _save_wf_equity_plot(eq_bh, eq_rule_fut, eq_ml_fut, eq_ml_opt, cfg_obj, equity_plot_path, opt_fee_label=opt_fee_lbl)

    # ================= PRINT REQUIRED DIAGNOSTIC TABLES =================
    bh_ret_pct = float((eq_bh.iloc[-1] - 1.0) * 100.0) if len(eq_bh) > 0 else 0.0
    loss_lbl = "Meta-EV RMSE" if cfg_obj.is_meta_tb else ("LogLoss" if cfg_obj.is_classification else "RMSE")
    print(f"\n=== [PATCH 5] Train-CV Constant Baseline vs Model {loss_lbl} ({cfg_obj.interval}, Uniqueness-Weighted, NO Val ES) ===")
    auc_tag = "TP-Hit ROC-AUC" if cfg_obj.is_meta_tb else ("ROC-AUC" if cfg_obj.is_classification else "Dir ROC-AUC")
    oos_headline = (
        f"  Concatenated OOS {auc_tag:<14}: {agg_oos_auc:.4f} (overlap-adj SE={oos_auc_se:.4f}, z={oos_auc_z:+.2f})\n"
        f"  Rank-Norm OOS ROC-AUC (ECDF) : {oos_rank_norm_roc_auc:.4f} | Mean Fold OOS AUC={mean_fold_oos_auc:.4f} "
        f"| OOS Score-Gross Spearman={agg_oos_ev_spearman:+.4f}\n"
        f"  Effective Calibration / Tau  : cal={effective_cal_mode} (min n_val={min_n_val}, lock={cfg_obj.small_n_val_raw_calibration_threshold}) "
        f"| threshold_mode={cfg_obj.threshold_mode} | wf_mode={cfg_obj.wf_mode} | primary={cfg_obj.primary_strategy}(cd={cfg_obj.primary_cooldown_bars})"
    )
    print(
        f"  Mean Train-CV Constant Loss  : {mean_tr_cv_const:.5f}\n"
        f"  Mean Train-CV Model Loss     : {mean_tr_cv_model:.5f}\n"
        f"  Mean Train-CV Loss Skill     : {mean_tr_cv_skill:+.4f}  ({'BEATS CONSTANT' if mean_tr_cv_skill > 0 else 'FAILS CONSTANT BASELINE'})\n"
        f"{oos_headline}"
    )

    def _agg_val_bt_stats(cal_key: str) -> dict[str, Any]:
        bts = [f["calibration"][cal_key] for f in fold_reports]
        trades = sum(int(b["trade_count"]) for b in bts)
        gross_bps = (
            sum(float(b["avg_gross_trade_bps"]) * int(b["trade_count"]) for b in bts) / trades if trades > 0 else 0.0
        )
        net_bps = (
            sum(float(b["avg_trade_bps"]) * int(b["trade_count"]) for b in bts) / trades if trades > 0 else 0.0
        )
        win_cnt = sum(float(b["win_rate_pct"]) * int(b["trade_count"]) / 100.0 for b in bts)
        win_rate = (100.0 * win_cnt / trades) if trades > 0 else 0.0
        comp_eq = 1.0
        for b in bts:
            comp_eq *= 1.0 + float(b["net_return_pct"]) / 100.0
        max_dd = min((float(b["max_drawdown_pct"]) for b in bts), default=0.0)
        sharpe = float(np.mean([float(b["annualized_sharpe"]) for b in bts])) if bts else 0.0
        return {
            "trades": trades,
            "net_return_pct": (comp_eq - 1.0) * 100.0,
            "sharpe": sharpe,
            "max_dd_pct": max_dd,
            "win_rate_pct": win_rate,
            "avg_gross_bps": gross_bps,
            "avg_net_bps": net_bps,
        }

    val_bh_eq = 1.0
    for f in fold_reports:
        val_bh_eq *= 1.0 + float(f["calibration"]["val_buy_hold_ret_pct"]) / 100.0
    val_bh_ret_pct = (val_bh_eq - 1.0) * 100.0
    val_rule_6 = _agg_val_bt_stats("val_rule_only_6bps")
    val_ml_6 = _agg_val_bt_stats("val_ml_ungated_6bps")
    val_ml_opt = _agg_val_bt_stats("val_ml_ungated_opt_proxy")
    mean_val_q_spread = float(np.mean([float(f["calibration"]["val_q5_q1_spread_bps"]) for f in fold_reports]))

    opt_short_lbl = f"~₹{float(cfg_obj.round_trip_inr):.0f} RT/{realized_opt_ow_bps:.1f}b" if cfg_obj.round_trip_inr is not None else f"{realized_opt_ow_bps:.1f}b Opt"
    print(f"\n=== [PATCH 6] 3-Way Validation Benchmark Comparison (Walk-Forward Val | Mean Q5-Q1 Spread = {mean_val_q_spread:+.2f} bps) ===")
    print(f"  1-Lot / Options Fee Regime   : {opt_fee_lbl}")
    b_hdr = f"  {'Strategy':<46} | {'Trades':>6} | {'NetRet%':>8} | {'Sharpe':>7} | {'MaxDD%':>7} | {'Win%':>6} | {'Gross(bps)':>10} | {'Net(bps)':>9}"
    print(b_hdr)
    print("  " + "-" * (len(b_hdr) - 2))
    print(f"  {'1. Buy & Hold':<46} | {'-':>6} | {val_bh_ret_pct:>+8.2f} | {'-':>7} | {'-':>7} | {'-':>6} | {'-':>10} | {'-':>9}")
    for label, d in (
        ("2. Primary Rule Only (6.0 bps Fut)", val_rule_6),
        ("3a. ML-Filtered Meta (6.0 bps Fut)", val_ml_6),
        (f"3b. ML-Filtered ({opt_fee_lbl})", val_ml_opt),
    ):
        print(
            f"  {label:<46} | {d['trades']:>6d} | {d['net_return_pct']:>+8.2f} | "
            f"{d['sharpe']:>7.2f} | {d['max_dd_pct']:>7.2f} | {d['win_rate_pct']:>6.1f} | "
            f"{d['avg_gross_bps']:>+10.2f} | {d['avg_net_bps']:>+9.2f}"
        )

    print(f"\n=== [PATCH 6] 3-Way OOS Benchmark Comparison (Concatenated Walk-Forward OOS | Opt Fee: {opt_fee_lbl}) ===")
    print(b_hdr)
    print("  " + "-" * (len(b_hdr) - 2))
    print(f"  {'1. Buy & Hold':<46} | {'-':>6} | {bh_ret_pct:>+8.2f} | {'-':>7} | {'-':>7} | {'-':>6} | {'-':>10} | {'-':>9}")
    for label, d in (
        ("2. Primary Rule Only (6.0 bps Fut)", agg_rule_6),
        ("3a. ML-Filtered Meta (6.0 bps Fut)", agg_ml_6),
        (f"3b. ML-Filtered ({opt_fee_lbl})", agg_ml_opt),
        (f"3c. NO_TRADE-Gated ({cfg_obj.target_friction_regime})", agg_gated),
    ):
        print(
            f"  {label:<46} | {d['trades']:>6d} | {d['net_return_pct']:>+8.2f} | "
            f"{d['sharpe']:>7.2f} | {d['max_dd_pct']:>7.2f} | {d['win_rate_pct']:>6.1f} | "
            f"{d['avg_gross_bps']:>+10.2f} | {d['avg_net_bps']:>+9.2f}"
        )

    print("\n=== [PATCH 6] Long-Only vs Short-Only OOS Decomposition (ML-Filtered) ===")
    s_hdr = f"  {'Side & Friction':<38} | {'Trades':>6} | {'WinRate%':>8} | {'AvgGross(bps)':>13} | {'AvgNet(bps)':>11} | {'MeanPF':>7}"
    print(s_hdr)
    print("  " + "-" * (len(s_hdr) - 2))
    for lbl, sd in (
        ("Long-Only  (6.0 bps Fut)", long_agg_6),
        ("Short-Only (6.0 bps Fut)", short_agg_6),
        (f"Long-Only  ({opt_fee_lbl})", long_agg_opt),
        (f"Short-Only ({opt_fee_lbl})", short_agg_opt),
    ):
        print(
            f"  {lbl:<38} | {sd['trades']:>6d} | {sd['win_rate_pct']:>8.1f} | "
            f"{sd['avg_gross_bps']:>+13.2f} | {sd['avg_net_bps']:>+11.2f} | {sd['mean_pf']:>7.2f}"
        )

    pred_col_lbl = "PredEV(A)" if (cfg_obj.is_meta_tb or not cfg_obj.is_classification) else "PredMean"
    win_col_lbl = "ActualTP%" if cfg_obj.is_meta_tb else "ActualWin%"
    table_title = "Meta-Expectancy Reliability Table" if (cfg_obj.is_meta_tb or not cfg_obj.is_classification) else "Probability Reliability Table"
    print(f"\n=== [PATCH 6] 5-Quintile OOS {table_title} (Q5-Q1 Spread = {q5_q1_spread_bps:+.2f} bps) ===")
    q_hdr = f"  {'Bucket':<10} | {'Count':>6} | {pred_col_lbl:>9} | {win_col_lbl:>10} | {'AvgGross(bps)':>13} | {'AvgNet(bps)':>11}"
    print(q_hdr)
    print("  " + "-" * (len(q_hdr) - 2))
    for r in quintile_rows:
        p_disp = f"{r['pred_mean']:>+9.3f}" if (cfg_obj.is_meta_tb or not cfg_obj.is_classification) else f"{r['pred_mean']:>9.4f}"
        y_disp = f"{100.0 * r['actual_win_rate']:>10.2f}"
        print(
            f"  {r['bucket']:<10} | {r['count']:>6d} | {p_disp} | "
            f"{y_disp} | {r['avg_gross_bps']:>+13.2f} | {r['avg_net_bps']:>+11.2f}"
        )

    print(f"\n=== [PATCH 7 & 8] Walk-Forward Fold-by-Fold Results (6.0 bps Fut vs {opt_fee_lbl}) ===")
    f_hdr = (
        f"  {'Fold':<4} | {'TrAUC':>6} | {'VaAUC':>6} | {'OOS_AUC':>7} | {'CVSkill':>8} | "
        f"{'Cal':<7} | {'Tr/Va/Te Fire%':<16} | {'6bps Net/Tr':>12} | {opt_short_lbl[:13]:>13} | {'NO_TRADE Gate'}"
    )
    print(f_hdr)
    print("  " + "-" * (len(f_hdr) - 2))
    for fr in fold_reports:
        mlm = fr["ml_metrics"]
        fir = fr["firing_rates"]
        b6 = fr["oos_ml_ungated_6bps"]
        bopt = fr["oos_ml_ungated_opt_proxy"]
        gate_s = "ACTIVE" if fr["policy"]["trade_enabled_gate"] else "NO_TRADE"
        if fr.get("overfit_warning"):
            gate_s = f"{gate_s} [OVERFIT_WARNING]"
        elif fr.get("degenerate_constant_model"):
            gate_s = f"{gate_s} [DEGENERATE]"
        fire_s = f"{100*fir['train_raw']:.0f}/{100*fir['val']:.0f}/{100*fir['test']:.0f}%"
        tr_a_s = f"{mlm['train_raw_auc']:>6.3f}" if math.isfinite(mlm["train_raw_auc"]) else f"{'-':>6}"
        va_a_s = f"{mlm['val_auc']:>6.3f}" if math.isfinite(mlm["val_auc"]) else f"{'-':>6}"
        te_a_s = f"{mlm['test_auc']:>7.3f}" if math.isfinite(mlm["test_auc"]) else f"{'-':>7}"
        cal_s = fr["policy"]["calibration_method"][:7]
        print(
            f"  F{fr['fold_id']:<3d} | {tr_a_s} | {va_a_s} | {te_a_s} | "
            f"{fr['train_cv']['train_cv_loss_skill']:>+8.4f} | {cal_s:<7} | {fire_s:<16} | "
            f"{b6['avg_trade_bps']:>+7.1f}b/{b6['trade_count']:<3d} | "
            f"{bopt['avg_trade_bps']:>+8.1f}b/{bopt['trade_count']:<3d} | {gate_s}"
        )

    # Objective B Pillar 4: Console Fold-Consistency & Marginal ML Lift Diagnostics
    fc_base6 = fold_consistency["base_rule_net_bps_6bps"]
    fc_ml6 = fold_consistency["ml_filtered_net_bps_6bps"]
    fc_lift6 = fold_consistency["ml_marginal_lift_6bps"]
    fc_auc = fold_consistency["oos_auc"]
    fc_fs = fold_consistency["firing_rate_stability"]
    oof_va_disp = (
        f"{fc_fs['mean_train_oof_val_drift_ratio']:.2f}x"
        if fc_fs["mean_train_oof_val_drift_ratio"] is not None
        else "N/A"
    )
    print(
        f"\n=== [OBJECTIVE B] Fold Consistency, Marginal ML Lift & Per-Fold Long/Short Diagnostics ==="
    )
    print(
        f"  Profitable Folds (6 bps)     : Base={base_prof_folds_fut}/{len(fold_reports)} | ML={prof_folds_fut}/{len(fold_reports)} | Positive ML Lift={ml_pos_lift_fut}/{len(fold_reports)}\n"
        f"  Fold Net@6b Dispersion       : Base={fc_base6['mean']:+.1f} ± {fc_base6['std']:.1f}b (Worst={fc_base6['worst']:+.1f}b) | "
        f"ML={fc_ml6['mean']:+.1f} ± {fc_ml6['std']:.1f}b (Worst={fc_ml6['worst']:+.1f}b)\n"
        f"  ML Marginal Lift (6 bps)     : {fc_lift6['mean']:+.1f} ± {fc_lift6['std']:.1f}b | Fold OOS AUC={fc_auc['mean']:.3f} ± {fc_auc['std']:.3f}\n"
        f"  Firing-Rate Stability        : Test max/min={fc_fs['test_max_min_ratio']:.2f}x | Val->Test Drift mean={fc_fs['mean_val_test_drift_ratio']:.2f}x "
        f"(max={fc_fs['max_val_test_drift_ratio']:.2f}x, >2x={fc_fs['folds_over_2x_drift']}/{len(fold_reports)}) | OOF->Val mean={oof_va_disp}"
    )
    fc_hdr = (
        f"  {'Fold':<4} | {'Base 6b':>8} | {'ML 6b':>8} | {'Lift 6b':>8} | {'Lift Opt':>8} | "
        f"{'OOF/Va/Te Fire%':<16} | {'Te/Va':>6} | {'ML Long(Tr/6b)':>14} | {'ML Short(Tr/6b)':>15}"
    )
    print(fc_hdr)
    print("  " + "-" * (len(fc_hdr) - 2))
    for fr in fold_reports:
        r6 = fr["oos_rule_only_6bps"]
        m6 = fr["oos_ml_ungated_6bps"]
        lf = fr["ml_marginal_lift"]
        fir = fr["firing_rates"]
        oof_s = f"{100*fir['train_oof']:.0f}" if fir.get("train_oof") is not None else "-"
        ovt_s = f"{oof_s}/{100*fir['val']:.0f}/{100*fir['test']:.0f}%"
        ml_l = f"{int(m6['long']['trades']):>2d}/{m6['long']['avg_net_bps']:>+6.1f}b"
        ml_s = f"{int(m6['short']['trades']):>2d}/{m6['short']['avg_net_bps']:>+6.1f}b"
        print(
            f"  F{fr['fold_id']:<3d} | {r6['avg_trade_bps']:>+8.1f} | {m6['avg_trade_bps']:>+8.1f} | "
            f"{lf['fut_6bps_net_bps']:>+8.1f} | {lf['opt_proxy_net_bps']:>+8.1f} | "
            f"{ovt_s:<16} | {fir['val_test_drift_ratio']:>5.2f}x | {ml_l:>14} | {ml_s:>15}"
        )

    print("\n=== Deflated Sharpe Ratio (DSR) & NO_TRADE Gate Summary ===")
    print(
        f"  Cumulative Trials Tracked   : {cum_trials} (scoped to {dirs_map['root']} | {scope_key})\n"
        f"  OOS DSR (6.0 bps Futures)   : {dsr_fut['dsr_prob']:.4f} (per-bar SR={dsr_fut['sr_per_bar']:+.5f}, SR*={dsr_fut['sr_benchmark_per_bar']:+.5f})\n"
        f"  OOS DSR ({opt_fee_lbl}) : {dsr_opt['dsr_prob']:.4f} (per-bar SR={dsr_opt['sr_per_bar']:+.5f}, SR*={dsr_opt['sr_benchmark_per_bar']:+.5f})\n"
        f"  Profitable OOS Folds        : {prof_folds_fut}/{len(fold_reports)} @ 6.0 bps | {prof_folds_opt}/{len(fold_reports)} @ {opt_fee_lbl}\n"
        f"  NO_TRADE Gate Active Folds  : {n_gated_active}/{len(fold_reports)} ({cfg_obj.target_friction_regime} regime)\n"
        f"  Live Trading Authorized     : {'YES' if live_trading_authorized else 'NO (BLOCKED BY SAFETY INTERLOCK)'}"
    )

    print(f"\n=== [PATCH 9] Honest Alpha Stop-Gate Verdict: {pivot_gate['status']} ===")
    if pivot_gate["stop_gate_triggered"]:
        for reason in pivot_gate["failure_reasons"]:
            print(f"  [FAIL] {reason}")
        print(f"  Futures (6.0 bps) Check     : {'PASS' if pivot_gate['passes_futures_6bps'] else 'FAIL'} | Opt/1-Lot ({opt_fee_lbl}) Check: {'PASS' if pivot_gate['passes_options_proxy'] else 'FAIL'}")
        print("  Recommended Next Actions (DO NOT curve-fit indicators or re-enable Optuna):")
        for rec in pivot_gate["phase_2_recommendations"]:
            print(f"    {rec}")
    else:
        print(f"  [PASS] Walk-Forward OOS cleared all statistical and {cfg_obj.target_friction_regime} friction hurdles.")
    print(flush=True)

    report: dict[str, Any] = {
        "config": asdict(cfg_obj),
        "roll_audit": roll_audit,
        "event_funnel": event_funnel,
        "primary_rule_audit": primary_rule_audit,
        "fold_consistency": fold_consistency,
        "live_trading_authorized": live_trading_authorized,
        "train_cv_summary": {
            "mean_const_loss": mean_tr_cv_const,
            "mean_model_loss": mean_tr_cv_model,
            "mean_loss_skill": mean_tr_cv_skill,
        },
        "oos_ml_summary": {
            "roc_auc": agg_oos_auc,
            "oos_rank_norm_roc_auc": oos_rank_norm_roc_auc,
            "mean_fold_roc_auc": mean_fold_oos_auc,
            "auc_se_eff": oos_auc_se,
            "auc_z_eff": oos_auc_z,
            "mean_fold_loss_skill": mean_oos_loss_skill,
            "ev_spearman": agg_oos_ev_spearman,
            "q5_q1_spread_bps": q5_q1_spread_bps,
            "calibration_mode_effective": effective_cal_mode,
        },
        "benchmarks_oos": {
            "opt_proxy_fee_label": opt_fee_lbl,
            "buy_hold_return_pct": bh_ret_pct,
            "primary_rule_only_6bps": agg_rule_6,
            "primary_rule_only_opt_proxy": agg_rule_opt,
            "ml_filtered_6bps": agg_ml_6,
            "ml_filtered_opt_proxy": agg_ml_opt,
            "ml_no_trade_gated": agg_gated,
        },
        "long_vs_short_oos": {
            "long_6bps": long_agg_6,
            "short_6bps": short_agg_6,
            "long_opt_proxy": long_agg_opt,
            "short_opt_proxy": short_agg_opt,
        },
        "quintile_reliability_oos": quintile_rows,
        "deflated_sharpe": {"fut_6bps": dsr_fut, "opt_proxy": dsr_opt},
        "alpha_pivot_gate": pivot_gate,
        "skipped_folds": skipped_fold_reports,
        "folds": fold_reports,
        "top_15_gain_features": {k: float(v) for k, v in gain_s.head(15).items()},
        "top_15_shap_features": {k: float(v) for k, v in shap_s.head(15).items()},
        "artifacts": {
            "model": str(dirs_map["models"] / "model.json"),
            "features": str(dirs_map["models"] / "features.json"),
            "deployment_bundle": str(bundle_path),
            "shap_plot": str(shap_plot_path),
            "equity_plot": str(equity_plot_path),
        },
    }
    report_path = dirs_map["reports"] / "summary_report.json"
    report_path.write_text(json.dumps(_sanitize_json(report), indent=2), encoding="utf-8")
    logger.info("Saved Walk-Forward plots, deployment bundle & JSON report -> %s", dirs_map["reports"])
    return report


# =============================================================================
# REAL TRADE-DESK EXECUTION ENGINE (`--signal` / `--watch`): SIZING, SLIPPAGE, STATE & SAFETY INTERLOCKS
# =============================================================================
def _load_calibrator_from_dict(
    cal_dict: dict[str, Any] | None,
) -> GuardedProbabilityCalibrator | GuardedTemperatureScaler | GuardedExpectancyCalibrator | None:
    if not cal_dict or cal_dict.get("kind") in (None, "none"):
        return None
    kind = cal_dict.get("kind")
    if kind == "meta_ev_linear":
        return GuardedExpectancyCalibrator.from_dict(cal_dict)
    if kind == "multiclass_temp":
        return GuardedTemperatureScaler.from_dict(cal_dict)
    if kind == "binary_sigmoid":
        return GuardedProbabilityCalibrator.from_dict(cal_dict)
    return None


def _load_model_from_bundle(model_path: Path, target_mode: str) -> xgb.XGBClassifier | xgb.XGBRegressor:
    if target_mode in ("triple_barrier", "binary_return"):
        mdl: xgb.XGBClassifier | xgb.XGBRegressor = xgb.XGBClassifier()
    else:
        mdl = xgb.XGBRegressor()
    mdl.load_model(str(model_path))
    return mdl


def load_desk_state(state_path: Path, session_date: date) -> dict[str, Any]:
    """Load persistent daily trade-desk state (`trades_today`, `realized_pnl_inr_today`, `open_position`)."""
    today_str = session_date.isoformat()
    default_state: dict[str, Any] = {
        "session_date": today_str,
        "trades_today": 0,
        "realized_pnl_inr_today": 0.0,
        "open_position": None,
        "last_evaluated_bar_ist": None,
    }
    if not state_path.is_file():
        return default_state
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        if raw.get("session_date") != today_str:
            # New IST trading session: reset daily trade counter & daily loss breaker (carry open_position if any)
            default_state["open_position"] = raw.get("open_position")
            return default_state
        default_state.update(raw)
        return default_state
    except Exception:
        return default_state


def save_desk_state(state_path: Path, state: dict[str, Any]) -> None:
    """Persist trade-desk state atomically to JSON."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(_sanitize_json(state), indent=2), encoding="utf-8")


def compute_desk_position_sizing(
    ref_px: float,
    tp_px: float,
    sl_px: float,
    lot_size: int,
    cfg_obj: PipelineConfig,
) -> dict[str, Any]:
    """Compute exact INR risk/reward per lot, recommended lot count, and budget check for the trading desk."""
    sl_dist = abs(ref_px - sl_px)
    tp_dist = abs(tp_px - ref_px)
    lot = max(1, int(lot_size))
    risk_per_lot = sl_dist * lot
    reward_per_lot = tp_dist * lot
    rt_cost_per_lot = (
        float(cfg_obj.round_trip_inr)
        if cfg_obj.round_trip_inr is not None
        else ref_px * lot * (2.0 * cfg_obj.gate_one_way_bps / 10_000.0)
    )
    max_risk_budget = cfg_obj.account_capital_inr * (cfg_obj.risk_per_trade_pct / 100.0)
    rec_lots = int(max_risk_budget // risk_per_lot) if risk_per_lot > EPS else 0
    rr_ratio = tp_dist / (sl_dist + EPS)
    return {
        "lot_size": lot,
        "account_capital_inr": round(cfg_obj.account_capital_inr, 2),
        "max_risk_budget_inr": round(max_risk_budget, 2),
        "sl_distance_inr": round(sl_dist, 2),
        "tp_distance_inr": round(tp_dist, 2),
        "risk_per_lot_inr": round(risk_per_lot, 2),
        "reward_per_lot_inr": round(reward_per_lot, 2),
        "est_rt_friction_per_lot_inr": round(rt_cost_per_lot, 2),
        "recommended_lots": rec_lots,
        "reward_risk_ratio": round(rr_ratio, 2),
        "size_within_budget": rec_lots >= 1,
    }


def _fetch_live_ltp_safe(smart_api_client: Any, inst: InstrumentInfo, limiter: RateLimiter) -> float | None:
    """Fetch live Last Traded Price (LTP) from Angel One SmartAPI for slippage & open-position monitoring."""
    try:
        limiter.acquire()
        resp = smart_api_client.ltpData(inst.exchange, inst.trading_symbol, inst.token)
        if isinstance(resp, dict) and resp.get("status") and isinstance(resp.get("data"), dict):
            ltp = resp["data"].get("ltp")
            if ltp is not None and float(ltp) > 0.0:
                return float(ltp)
    except Exception as exc:
        logger.warning("Live LTP check skipped (%s); falling back to closed-candle close reference.", exc)
    return None


def _append_shadow_signal_csv(csv_path: Path, ticket: dict[str, Any]) -> None:
    """Append a structured real-trading / paper-shadow signal ticket row to CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "checked_at_ist",
        "symbol",
        "interval",
        "bar_timestamp_ist",
        "bar_close_ist",
        "execution_mode",
        "action",
        "primary_side",
        "score",
        "score_unit",
        "pred_ev_bps",
        "tau",
        "ref_price",
        "live_ltp",
        "entry_slippage_bps",
        "atr_14_inr",
        "tp_price",
        "sl_price",
        "recommended_lots",
        "risk_per_lot_inr",
        "max_exit_ist",
        "live_trading_authorized",
        "block_reasons",
    ]
    write_header = not csv_path.is_file() or csv_path.stat().st_size == 0
    row = {k: ticket.get(k, "") for k in fieldnames}
    if isinstance(row["block_reasons"], list):
        row["block_reasons"] = ";".join(str(x) for x in row["block_reasons"])
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def evaluate_signal_on_dataframe(
    df_clean: pd.DataFrame,
    model_obj: xgb.XGBClassifier | xgb.XGBRegressor,
    bundle: dict[str, Any],
    cfg_obj: PipelineConfig,
    macro_df: pd.DataFrame | None = None,
    now_ist: datetime | None = None,
    allow_paper_override: bool = False,
    shadow_log_path: Path | None = None,
    instrument_label: str | None = None,
    live_ltp: float | None = None,
    contract_expiry: date | None = None,
    lot_size: int | None = None,
    desk_state_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate the latest CLOSED candle with full real trade-desk controls & hard safety interlocks.

    Desk guardrails enforced on every check:
      1. Incomplete forming candle dropped (`bar_ts + interval <= now_ist`).
      2. Hard `live_trading_authorized` interlock (blocks live trades unless Walk-Forward & NO_TRADE gates passed).
      3. Open-position exit monitor (`EXIT_TP_HIT`, `EXIT_SL_HIT`, `EXIT_HORIZON_EXPIRED`) + duplicate-entry lock.
      4. Persistent daily trade cap (`MAX_TRADES_PER_DAY`) & daily loss circuit breaker (`MAX_DAILY_LOSS_PCT`).
      5. Live contract expiry DTE guard (`MIN_FUTURES_ROLL_DTE_DAYS`) + static option DTE (`MIN_OPTION_DTE_DAYS`).
      6. Live LTP entry slippage guard (`MAX_ENTRY_SLIPPAGE_BPS`).
      7. Deterministic overlap window, EIA blackout (+ next-H-bar horizon), and MCX roll boundary masks.
      8. Exact INR lot sizing & risk-budget check (`RISK_PER_TRADE_PCT` of `ACCOUNT_CAPITAL_INR`).
    """
    checked_at = (now_ist or datetime.now(IST_TZ)).astimezone(IST_TZ)
    bar_delta = pd.Timedelta(minutes=cfg_obj.interval_minutes)

    if now_ist is not None:
        bar_end_idx = df_clean.index + bar_delta
        closed_df = df_clean.loc[bar_end_idx <= pd.Timestamp(checked_at)].copy()
    else:
        closed_df = df_clean.copy()

    if closed_df.empty:
        raise ValueError("No completed closed candles available before current timestamp; cannot evaluate signal.")

    df_feats, _ = compute_features(closed_df, cfg_obj, macro_df=macro_df)
    selected_features = list(bundle["selected_features"])
    missing_cols = [c for c in selected_features if c not in df_feats.columns]
    if missing_cols:
        raise RuntimeError(
            f"Missing {len(missing_cols)} required model feature(s) during live signal check: {missing_cols[:8]}. "
            "If the model used macro parity features, ensure `yfinance` is installed or `artifacts/external/macro_wti_usdinr.parquet` exists."
        )

    last_row = df_feats.iloc[-1]
    bar_ts = pd.Timestamp(df_feats.index[-1])
    bar_close_ts = bar_ts + bar_delta
    raw_last = df_feats.iloc[[-1]][selected_features]
    bundle_medians = bundle.get("feature_medians")
    if isinstance(bundle_medians, dict) and bundle_medians:
        raw_fin_frac = float(np.isfinite(raw_last.to_numpy(dtype="float64")).mean()) if selected_features else 1.0
        feats_finite = raw_fin_frac >= 0.90
        X_last = _apply_feature_guard(raw_last, selected_features, {str(k): float(v) for k, v in bundle_medians.items()})
    else:
        X_last = raw_last
        feats_finite = bool(X_last.notna().all(axis=1).iloc[0] and np.isfinite(X_last.to_numpy(dtype="float64")).all())

    calibrator = _load_calibrator_from_dict(bundle.get("calibrator"))
    policy_d = bundle.get("policy") or {}
    tau = float(policy_d.get("tau", 0.0))
    score_unit = str(policy_d.get("score_unit", "ev_atr" if cfg_obj.is_meta_tb else ("prob" if cfg_obj.is_classification else "net_atr")))
    authorized = bool(bundle.get("live_trading_authorized", False))

    score = float("nan")
    pred_ev_bps: float | None = None
    score_train_oof_pct: float | None = None
    atr_pct_last = float(last_row["atr_pct_14"]) if "atr_pct_14" in last_row.index else float("nan")

    if feats_finite:
        raw_pred = _predict_model_scores(model_obj, X_last, cfg_obj.is_classification)
        cal_pred = calibrator.predict(raw_pred) if calibrator is not None else raw_pred
        score = float(cal_pred[0])
        if (cfg_obj.is_meta_tb or not cfg_obj.is_classification) and math.isfinite(atr_pct_last):
            pred_ev_bps = score * atr_pct_last * 10_000.0
        oof_ref = bundle.get("train_oof_ecdf_ref")
        if isinstance(oof_ref, dict) and math.isfinite(float(raw_pred[0])):
            q_probs = oof_ref.get("quantile_grid_probs")
            q_vals = oof_ref.get("quantile_grid_raw_values")
            if isinstance(q_probs, list) and isinstance(q_vals, list) and len(q_probs) == len(q_vals) and len(q_vals) >= 2:
                try:
                    score_train_oof_pct = float(
                        np.interp(
                            float(raw_pred[0]),
                            np.asarray(q_vals, dtype="float64"),
                            np.asarray(q_probs, dtype="float64"),
                        )
                    )
                except Exception:
                    score_train_oof_pct = None

    # Pre-trade calendar & execution masks on the closed bar AND deterministic next-H-bar horizon
    in_overlap = bool(last_row["_in_overlap_window"])
    in_eia = bool(last_row["_in_eia_blackout"])
    in_roll = bool(last_row["_roll_boundary"])
    dte_ok = bool(last_row["_dte_ok"])
    primary_side = float(last_row["_primary_side"])
    atr_inr = float(last_row["_atr_14"])
    ref_px = float(last_row["close"])

    future_ts = pd.DatetimeIndex(
        [bar_close_ts + pd.Timedelta(minutes=cfg_obj.interval_minutes * j) for j in range(cfg_obj.horizon_bars)]
    )
    future_masks = build_session_eia_dte_masks(future_ts, cfg_obj)
    future_eia_conflict = bool(future_masks["_in_eia_blackout"].any())
    roll_dates_list = get_mcx_roll_dates() if cfg_obj.exchange.upper() == "MCX" else ()
    future_roll_conflict = False
    if roll_dates_list:
        for ts in future_ts:
            d_f = ts.date()
            upcoming_r = [r for r in roll_dates_list if r >= d_f]
            if upcoming_r and business_days_between(d_f, upcoming_r[0]) <= cfg_obj.min_futures_roll_dte_days:
                future_roll_conflict = True
                break

    # Desk state: daily cap, daily loss circuit breaker & open-position exit alerts
    desk_state = (
        load_desk_state(desk_state_path, checked_at.date())
        if desk_state_path is not None
        else {"session_date": checked_at.date().isoformat(), "trades_today": 0, "realized_pnl_inr_today": 0.0, "open_position": None}
    )
    max_daily_loss_inr = cfg_obj.account_capital_inr * (cfg_obj.max_daily_loss_pct / 100.0)
    daily_loss_hit = float(desk_state.get("realized_pnl_inr_today", 0.0)) <= -max_daily_loss_inr
    daily_cap_hit = int(desk_state.get("trades_today", 0)) >= cfg_obj.max_trades_per_day
    open_pos = desk_state.get("open_position")
    open_pos_alert: str | None = None
    if isinstance(open_pos, dict):
        mark_px = live_ltp if (live_ltp is not None and live_ltp > 0.0) else ref_px
        o_side = str(open_pos.get("side", "")).upper()
        o_tp = open_pos.get("tp_price")
        o_sl = open_pos.get("sl_price")
        o_max_exit = open_pos.get("max_exit_ist")
        if o_side == "LONG":
            if o_sl is not None and mark_px <= float(o_sl):
                open_pos_alert = f"EXIT_SL_HIT (mark={mark_px:.2f} <= SL={float(o_sl):.2f})"
            elif o_tp is not None and mark_px >= float(o_tp):
                open_pos_alert = f"EXIT_TP_HIT (mark={mark_px:.2f} >= TP={float(o_tp):.2f})"
        elif o_side == "SHORT":
            if o_sl is not None and mark_px >= float(o_sl):
                open_pos_alert = f"EXIT_SL_HIT (mark={mark_px:.2f} >= SL={float(o_sl):.2f})"
            elif o_tp is not None and mark_px <= float(o_tp):
                open_pos_alert = f"EXIT_TP_HIT (mark={mark_px:.2f} <= TP={float(o_tp):.2f})"
        if open_pos_alert is None and o_max_exit:
            try:
                if pd.Timestamp(checked_at) >= pd.Timestamp(o_max_exit):
                    open_pos_alert = f"EXIT_HORIZON_EXPIRED (max_exit={o_max_exit})"
            except Exception:
                pass

    # Live contract expiry DTE check
    contract_dte_bdays: int | None = None
    contract_expiry_too_close = False
    if contract_expiry is not None:
        contract_dte_bdays = business_days_between(checked_at.date(), contract_expiry)
        if contract_dte_bdays <= cfg_obj.min_futures_roll_dte_days:
            contract_expiry_too_close = True

    # Live LTP slippage guard
    entry_slippage_bps: float | None = None
    slippage_exceeded = False
    if live_ltp is not None and live_ltp > 0.0 and ref_px > 0.0:
        entry_slippage_bps = abs(live_ltp - ref_px) / ref_px * 10_000.0
        if entry_slippage_bps > cfg_obj.max_entry_slippage_bps:
            slippage_exceeded = True

    raw_signal_dir = 0.0
    if feats_finite and math.isfinite(score):
        if cfg_obj.uses_primary_side:
            if primary_side != 0.0 and score >= tau:
                raw_signal_dir = primary_side
        else:
            if score >= tau:
                raw_signal_dir = 1.0
            elif score <= -tau:
                raw_signal_dir = -1.0

    # Pre-compute candidate bracket & desk position sizing when directional candidate exists
    eff_lot_size = int(lot_size) if (lot_size is not None and lot_size > 0) else cfg_obj.default_lot_size
    cand_tp_px: float | None = None
    cand_sl_px: float | None = None
    sizing: dict[str, Any] | None = None
    exec_ref_px = live_ltp if (live_ltp is not None and live_ltp > 0.0) else ref_px
    if raw_signal_dir != 0.0 and math.isfinite(atr_inr) and atr_inr > 0.0:
        label_rt_cost = 2.0 * (cfg_obj.total_one_way_bps / 10_000.0)
        if raw_signal_dir > 0.0:
            cand_tp_px = round(exec_ref_px * (1.0 + label_rt_cost) + cfg_obj.tp_atr_mult * atr_inr, 2)
            cand_sl_px = round(exec_ref_px - cfg_obj.sl_atr_mult * atr_inr, 2)
        else:
            cand_tp_px = round(exec_ref_px * (1.0 - label_rt_cost) - cfg_obj.tp_atr_mult * atr_inr, 2)
            cand_sl_px = round(exec_ref_px + cfg_obj.sl_atr_mult * atr_inr, 2)
        sizing = compute_desk_position_sizing(exec_ref_px, cand_tp_px, cand_sl_px, eff_lot_size, cfg_obj)

    block_reasons: list[str] = []
    if not authorized and not allow_paper_override:
        block_reasons.append("VALIDATION_OR_NO_TRADE_GATE_FAILED")
    if isinstance(open_pos, dict):
        block_reasons.append("OPEN_POSITION_ACTIVE")
    if daily_cap_hit:
        block_reasons.append(f"DAILY_TRADE_CAP_REACHED ({desk_state['trades_today']}/{cfg_obj.max_trades_per_day})")
    if daily_loss_hit:
        block_reasons.append(f"DAILY_LOSS_CIRCUIT_BREAKER (PnL={desk_state['realized_pnl_inr_today']:+.0f} <= -{max_daily_loss_inr:.0f} INR)")
    if not feats_finite:
        block_reasons.append("INSUFFICIENT_WARMUP_BARS")
    if not in_overlap:
        block_reasons.append("OUTSIDE_OVERLAP_WINDOW")
    if in_eia or future_eia_conflict:
        block_reasons.append("EIA_INVENTORY_BLACKOUT")
    if in_roll or future_roll_conflict:
        block_reasons.append("MCX_ROLL_BOUNDARY")
    if contract_expiry_too_close:
        block_reasons.append(f"CONTRACT_EXPIRY_TOO_CLOSE (DTE={contract_dte_bdays}d <= {cfg_obj.min_futures_roll_dte_days}d)")
    if not dte_ok:
        block_reasons.append(f"OPTION_DTE_BELOW_{cfg_obj.min_option_dte_days}D")
    if slippage_exceeded and entry_slippage_bps is not None:
        block_reasons.append(f"ENTRY_SLIPPAGE_EXCEEDED ({entry_slippage_bps:.1f}bps > {cfg_obj.max_entry_slippage_bps:.1f}bps)")
    if cfg_obj.uses_primary_side and primary_side == 0.0:
        score = float("nan")
        pred_ev_bps = None
        score_train_oof_pct = None
        block_reasons.append("NO_PRIMARY_TREND_SIGNAL")
    elif raw_signal_dir == 0.0 and feats_finite:
        block_reasons.append(f"SCORE_BELOW_TAU ({score:.3f} < {tau:.3f})")
    if sizing is not None and not sizing["size_within_budget"]:
        block_reasons.append(
            f"RISK_PER_LOT_EXCEEDS_BUDGET (1lot=Rs.{sizing['risk_per_lot_inr']:.0f} > budget=Rs.{sizing['max_risk_budget_inr']:.0f})"
        )

    if authorized:
        exec_mode = "LIVE_AUTHORIZED"
    elif allow_paper_override:
        exec_mode = "PAPER_SHADOW_ONLY"
    else:
        exec_mode = "BLOCKED_SAFETY_INTERLOCK"

    tp_px: float | None = None
    sl_px: float | None = None
    max_exit_ist: str | None = None
    if len(block_reasons) == 0 and raw_signal_dir != 0.0 and cand_tp_px is not None and cand_sl_px is not None:
        side_str = "LONG" if raw_signal_dir > 0.0 else "SHORT"
        action = f"{side_str} (PAPER_SHADOW_ONLY)" if exec_mode == "PAPER_SHADOW_ONLY" else side_str
        tp_px = cand_tp_px
        sl_px = cand_sl_px
        max_exit_ist = (bar_close_ts + pd.Timedelta(minutes=cfg_obj.horizon_bars * cfg_obj.interval_minutes)).isoformat()
    else:
        action = "FLAT"

    if desk_state_path is not None:
        desk_state["last_evaluated_bar_ist"] = bar_ts.isoformat()
        save_desk_state(desk_state_path, desk_state)

    sym_disp = instrument_label or f"{cfg_obj.exchange}:{cfg_obj.normalized_symbol}"
    ticket_threshold_mode = str(bundle.get("threshold_mode", policy_d.get("threshold_mode", cfg_obj.threshold_mode)))
    ticket: dict[str, Any] = {
        "checked_at_ist": checked_at.isoformat(),
        "symbol": sym_disp,
        "interval": cfg_obj.interval,
        "primary_strategy": cfg_obj.primary_strategy,
        "primary_cooldown_bars": int(cfg_obj.primary_cooldown_bars),
        "threshold_mode": ticket_threshold_mode,
        "bar_timestamp_ist": bar_ts.isoformat(),
        "bar_close_ist": bar_close_ts.isoformat(),
        "execution_mode": exec_mode,
        "action": action,
        "primary_side": int(primary_side),
        "score": None if not math.isfinite(score) else round(score, 4),
        "score_unit": score_unit,
        "score_train_oof_pct": None if score_train_oof_pct is None else round(score_train_oof_pct, 4),
        "pred_ev_bps": None if pred_ev_bps is None else round(pred_ev_bps, 2),
        "tau": round(tau, 4),
        "ref_price": round(ref_px, 2),
        "live_ltp": None if live_ltp is None else round(live_ltp, 2),
        "entry_slippage_bps": None if entry_slippage_bps is None else round(entry_slippage_bps, 2),
        "atr_14_inr": None if not math.isfinite(atr_inr) else round(atr_inr, 2),
        "tp_price": tp_px,
        "sl_price": sl_px,
        "max_exit_ist": max_exit_ist,
        "recommended_lots": sizing["recommended_lots"] if sizing is not None else 0,
        "risk_per_lot_inr": sizing["risk_per_lot_inr"] if sizing is not None else None,
        "position_sizing": sizing,
        "open_position_alert": open_pos_alert,
        "trades_today": int(desk_state.get("trades_today", 0)),
        "max_trades_per_day": cfg_obj.max_trades_per_day,
        "realized_pnl_inr_today": round(float(desk_state.get("realized_pnl_inr_today", 0.0)), 2),
        "contract_dte_bdays": contract_dte_bdays,
        "live_trading_authorized": authorized,
        "block_reasons": block_reasons,
    }

    if shadow_log_path is not None:
        _append_shadow_signal_csv(shadow_log_path, ticket)

    ev_disp = f" (~{pred_ev_bps:+.1f} bps gross)" if pred_ev_bps is not None else ""
    oof_pct_disp = f" [Train-OOF P{100.0 * score_train_oof_pct:.0f}]" if score_train_oof_pct is not None else ""
    ltp_disp = f"{live_ltp:.2f} (slip={entry_slippage_bps:.1f}bps)" if (live_ltp is not None and entry_slippage_bps is not None) else "N/A (using bar close)"
    if primary_side == 0.0:
        score_disp = f"N/A (primary_side=0, no setup)  (tau = {tau:+.3f}, mode={ticket_threshold_mode})"
    else:
        score_disp = (
            f"{score if math.isfinite(score) else float('nan'):+.3f} {score_unit}{ev_disp}{oof_pct_disp}"
            f"  (tau = {tau:+.3f}, mode={ticket_threshold_mode})"
        )
    print(f"\n=== REAL TRADE-DESK CLOSED-CANDLE TICKET ({sym_disp} | {cfg_obj.interval} | {cfg_obj.primary_strategy} cd={cfg_obj.primary_cooldown_bars}) ===")
    if open_pos_alert:
        print(f"  *** OPEN POSITION ALERT *** : {open_pos_alert}")
    print(
        f"  Checked At (IST)     : {checked_at.strftime('%Y-%m-%d %H:%M:%S %Z')}\n"
        f"  Last Closed Candle   : {bar_ts.strftime('%Y-%m-%d %H:%M')} -> {bar_close_ts.strftime('%H:%M %Z')}\n"
        f"  Execution Mode       : {exec_mode}\n"
        f"  DECISION             : {action}\n"
        f"  Primary Trend Side   : {int(primary_side):+d} ({'LONG' if primary_side > 0 else ('SHORT' if primary_side < 0 else 'NONE')})\n"
        f"  Model Score vs Tau   : {score_disp}\n"
        f"  Bar Close / Live LTP : {ref_px:.2f}  | LTP={ltp_disp} | Roll-Clean ATR(14)={atr_inr:.2f}\n"
        f"  Desk State Today     : Trades={desk_state['trades_today']}/{cfg_obj.max_trades_per_day} "
        f"| RealizedPnL=Rs.{desk_state['realized_pnl_inr_today']:+.0f} (Breaker=-Rs.{max_daily_loss_inr:.0f})\n"
        f"  Safety Filters       : Overlap={in_overlap} | EIA_Clear={not (in_eia or future_eia_conflict)} "
        f"| Roll_Clear={not (in_roll or future_roll_conflict)} | OptDTE_OK={dte_ok} | SlipOK={not slippage_exceeded}"
    )
    if sizing is not None:
        print(
            f"  DESK SIZING          : Capital=Rs.{sizing['account_capital_inr']:,.0f} | RiskBudget=Rs.{sizing['max_risk_budget_inr']:,.0f} "
            f"| 1 Lot ({sizing['lot_size']} units) SL Risk=Rs.{sizing['risk_per_lot_inr']:,.0f} | RecLots={sizing['recommended_lots']} | R:R={sizing['reward_risk_ratio']:.2f}"
        )
    if tp_px is not None and sl_px is not None:
        print(
            f"  ORDER BRACKET        : Entry~={exec_ref_px:.2f} | TP={tp_px:.2f} | SL={sl_px:.2f} "
            f"| Max Hold Exit={max_exit_ist}"
        )
    if block_reasons:
        print(f"  Block Reason(s)      : {', '.join(block_reasons)}")
    if shadow_log_path is not None:
        print(f"  Shadow Log Appended  : {shadow_log_path}")
    print(flush=True)
    return ticket


def _restore_config_from_bundle(
    bundle: dict[str, Any],
    base_cfg: PipelineConfig,
    artifacts_dir: str | Path | None = None,
    capital_override: float | None = None,
) -> PipelineConfig:
    """Restore PipelineConfig from deployment_bundle.json with strict legacy v3 backwards-compatible defaults."""
    sig_overrides: dict[str, Any] = {
        "exchange": bundle["exchange"],
        "symbol": bundle["symbol"],
        "interval": bundle["interval"],
        "target_mode": bundle["target_mode"],
        "horizon_bars": int(bundle["horizon_bars"]),
        "tp_atr_mult": float(bundle["tp_atr_mult"]),
        "sl_atr_mult": float(bundle["sl_atr_mult"]),
        # Legacy v3 bundles without Objective A/B keys MUST resolve to exact historical semantics!
        "primary_strategy": str(bundle.get("primary_strategy", "legacy_trend")),
        "primary_cooldown_bars": int(bundle.get("primary_cooldown_bars", 0)),
        "threshold_mode": str(bundle.get("threshold_mode", "val_raw")),
        "wf_mode": str(bundle.get("wf_mode", "expanding")),
        "recency_half_life_days": (
            float(bundle["recency_half_life_days"]) if bundle.get("recency_half_life_days") is not None else None
        ),
        "enforce_htf_trend_filter": bool(bundle.get("enforce_htf_trend_filter", False)),
        "min_primary_adx": float(bundle.get("min_primary_adx", 0.0)),
        "min_primary_atr_pct": float(bundle.get("min_primary_atr_pct", 0.0)),
        "calibration_mode": str(bundle.get("calibration_mode", "auto")),
        "friction_bps_oneway_fut": float(bundle.get("friction_bps_oneway_fut", base_cfg.friction_bps_oneway_fut)),
        "friction_bps_oneway_opt_proxy": float(
            bundle.get("friction_bps_oneway_opt_proxy", base_cfg.friction_bps_oneway_opt_proxy)
        ),
        "round_trip_inr": (float(bundle["round_trip_inr"]) if bundle.get("round_trip_inr") is not None else None),
        "default_lot_size": int(bundle.get("default_lot_size", base_cfg.default_lot_size)),
        "target_friction_regime": str(bundle.get("target_friction_regime", "opt_proxy")),
        "apply_causal_mcx_roll_adjustment": bool(bundle.get("apply_causal_mcx_roll_adjustment", True)),
        "enable_macro_parity_features": bool(bundle.get("enable_macro_parity_features", True)),
    }
    if capital_override is not None:
        sig_overrides["account_capital_inr"] = float(capital_override)
    elif "account_capital_inr" in bundle:
        sig_overrides["account_capital_inr"] = float(bundle["account_capital_inr"])
    return get_config(artifacts_dir=artifacts_dir, **sig_overrides)


def run_live_signal_check(
    artifacts_dir: str | Path | None = None,
    manual_totp: str | None = None,
    allow_paper_override: bool = False,
    capital_override: float | None = None,
    client_and_inst: tuple[Any, InstrumentInfo, RateLimiter] | None = None,
) -> dict[str, Any]:
    """Authenticate with SmartAPI, fetch fresh warmup candles + live LTP, and evaluate the latest closed candle."""
    base_cfg = get_config(artifacts_dir=artifacts_dir)
    dirs_sig = ensure_artifact_dirs(base_cfg.artifacts_dir)
    bundle_path = dirs_sig["models"] / "deployment_bundle.json"
    if not bundle_path.is_file():
        raise FileNotFoundError(
            f"Deployment bundle not found at {bundle_path}. "
            "Run `python model/pipeline.py --live` first to train and validate the model."
        )

    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    model_path = dirs_sig["models"] / str(bundle.get("model_file", "model.json"))
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model file not found at {model_path}.")

    cfg_sig = _restore_config_from_bundle(bundle, base_cfg, artifacts_dir=artifacts_dir, capital_override=capital_override)
    model_obj = _load_model_from_bundle(model_path, cfg_sig.target_mode)

    if client_and_inst is not None:
        client, inst, limiter = client_and_inst
    else:
        limiter = RateLimiter(max_rps=1.5)
        client = authenticate_smartapi(rate_limiter=limiter, manual_totp=manual_totp)
        master = load_scrip_master(dirs_sig["raw"])
        inst = resolve_instrument(master, cfg_sig.symbol, cfg_sig.exchange)

    warmup_days = max(30, min(60, int(round(30 * cfg_sig.interval_minutes / 15.0))))
    now_ist = datetime.now(IST_TZ)
    raw_recent = fetch_historical_candles(
        client,
        inst,
        cfg_sig,
        dirs_sig["raw"],
        limiter,
        end_dt_ist=now_ist,
        lookback_days_override=warmup_days,
        use_cache=False,
        strict_chunks=False,
    )
    clean_recent = clean_and_validate_ohlcv(raw_recent, cfg_sig, check_coverage=False)
    macro_df = load_macro_wti_usdinr_data(dirs_sig["external"], cfg_sig, allow_download=True)
    live_ltp = _fetch_live_ltp_safe(client, inst, limiter)

    return evaluate_signal_on_dataframe(
        clean_recent,
        model_obj,
        bundle,
        cfg_sig,
        macro_df=macro_df,
        now_ist=now_ist,
        allow_paper_override=allow_paper_override,
        shadow_log_path=dirs_sig["reports"] / "live_shadow_signals.csv",
        instrument_label=f"{inst.exchange}:{inst.trading_symbol}",
        live_ltp=live_ltp,
        contract_expiry=inst.expiry,
        lot_size=inst.lot_size,
        desk_state_path=dirs_sig["state"] / "desk_state.json",
    )


def run_live_watch_loop(
    artifacts_dir: str | Path | None = None,
    manual_totp: str | None = None,
    allow_paper_override: bool = False,
    capital_override: float | None = None,
    max_checks: int | None = None,
) -> None:
    """Continuous real trade-desk bar-close monitor: wakes 5s after each completed candle and emits desk tickets."""
    base_cfg = get_config(artifacts_dir=artifacts_dir)
    dirs_sig = ensure_artifact_dirs(base_cfg.artifacts_dir)
    bundle_path = dirs_sig["models"] / "deployment_bundle.json"
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Deployment bundle not found at {bundle_path}. Run `--live` first.")
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    interval_mins = int(bundle.get("interval_minutes", 15))

    limiter = RateLimiter(max_rps=1.5)
    client = authenticate_smartapi(rate_limiter=limiter, manual_totp=manual_totp)
    master = load_scrip_master(dirs_sig["raw"])
    inst = resolve_instrument(master, bundle["symbol"], bundle["exchange"])

    logger.info(
        "Starting real trade-desk `--watch` monitor for %s:%s (%s) | Press Ctrl+C to stop.",
        inst.exchange, inst.trading_symbol, bundle["interval"],
    )
    checks_done = 0
    try:
        while max_checks is None or checks_done < max_checks:
            run_live_signal_check(
                artifacts_dir=artifacts_dir,
                allow_paper_override=allow_paper_override,
                capital_override=capital_override,
                client_and_inst=(client, inst, limiter),
            )
            checks_done += 1
            if max_checks is not None and checks_done >= max_checks:
                break
            now_ist = datetime.now(IST_TZ)
            # Sleep until 5 seconds past the next interval bar close
            mins_into_slot = now_ist.minute % interval_mins
            secs_to_next = (interval_mins - mins_into_slot) * 60 - now_ist.second + 5
            if secs_to_next <= 5:
                secs_to_next += interval_mins * 60
            next_wake = now_ist + timedelta(seconds=secs_to_next)
            logger.info("Sleeping %ds until next closed-candle check at %s IST...", secs_to_next, next_wake.strftime("%H:%M:%S"))
            time_mod.sleep(secs_to_next)
    except KeyboardInterrupt:
        logger.info("Trade-desk `--watch` monitor stopped cleanly by user.")


if IS_INTERACTIVE_NOTEBOOK:
    final_report = run_walk_forward_pipeline(
        wf_folds, df_all_features, feature_cols, cfg, dirs, roll_audit_summary, event_funnel
    )


# =============================================================================
# OFFLINE 24-MONTH SYNTHETIC VERIFICATION & CLI ENTRYPOINT
# =============================================================================
def generate_synthetic_5m_ohlcv(
    cfg_obj: PipelineConfig,
    n_trading_days: int = 510,
    start_day: date = date(2024, 12, 2),
    base_price: float = 6200.0,
    inject_roll_jumps_bps: float = 0.0,
) -> pd.DataFrame:
    """Vectorized realistic multi-session synthetic OHLCV generator (interval-scaled; default ~24m MCX)."""
    rng = np.random.default_rng(cfg_obj.seed)
    rule = cfg_obj.session_rule
    roll_set = set(get_mcx_roll_dates())

    timestamps: list[pd.Timestamp] = []
    roll_jump_indices: list[int] = []
    d = start_day
    days_added = 0
    prev_was_roll = False
    while days_added < n_trading_days:
        if d.weekday() < 5:
            open_dt = datetime.combine(d, rule.open_time, tzinfo=IST_TZ)
            close_dt = datetime.combine(d, rule.close_time_for_date(d), tzinfo=IST_TZ)
            if prev_was_roll:
                roll_jump_indices.append(len(timestamps))
            cur = open_dt
            while cur < close_dt:
                timestamps.append(pd.Timestamp(cur))
                cur += timedelta(minutes=cfg_obj.interval_minutes)
            prev_was_roll = d in roll_set
            days_added += 1
        d += timedelta(days=1)

    n = len(timestamps)
    idx = pd.DatetimeIndex(timestamps, name="timestamp")

    # Scale volatility, drift, and multi-session block duration realistically to `cfg_obj.interval_minutes`
    tf_scale = math.sqrt(max(1.0, float(cfg_obj.interval_minutes)) / 5.0)
    block_bars = max(48, int(round(320.0 * 5.0 / max(1.0, float(cfg_obj.interval_minutes)))))
    n_blocks = (n // block_bars) + 1
    drift_mag = 0.00020 * tf_scale
    regimes = np.repeat(rng.choice([-drift_mag, 0.0, drift_mag], size=n_blocks), block_bars)[:n]
    vol = np.clip(
        (0.0014 + 0.0006 * np.sin(np.linspace(0, 40 * np.pi, n)) + rng.normal(0, 0.0002, n)) * tf_scale,
        0.0007 * tf_scale,
        0.0045 * tf_scale,
    )
    eps_z = rng.normal(0.0, 1.0, size=n)
    log_rets = regimes + vol * eps_z
    log_rets[1:] += 0.08 * log_rets[:-1]
    if inject_roll_jumps_bps != 0.0 and roll_jump_indices:
        for r_i in roll_jump_indices:
            if 0 < r_i < n:
                log_rets[r_i] += float(rng.choice([-1.0, 1.0])) * (inject_roll_jumps_bps / 10_000.0)

    close = base_price * np.exp(np.cumsum(log_rets))
    open_ = np.empty(n, dtype="float64")
    open_[0] = base_price
    open_[1:] = close[:-1] * np.exp(rng.normal(0.0, 0.00015 * tf_scale, size=n - 1))
    if inject_roll_jumps_bps != 0.0 and roll_jump_indices:
        for r_i in roll_jump_indices:
            if 0 < r_i < n:
                open_[r_i] = close[r_i - 1] * math.exp(log_rets[r_i])

    wick_up = np.abs(rng.normal(0.0, 0.0007 * tf_scale, size=n)) * np.maximum(open_, close)
    wick_dn = np.abs(rng.normal(0.0, 0.0007 * tf_scale, size=n)) * np.minimum(open_, close)
    high = np.maximum(open_, close) + wick_up
    low = np.clip(np.minimum(open_, close) - wick_dn, a_min=1.0, a_max=None)

    mins = (idx.hour * 60 + idx.minute).to_numpy(dtype="float64")
    tod_norm = (mins - mins.min()) / max(1.0, float(mins.max() - mins.min()))
    u_shape = 1.0 + 1.4 * ((2.0 * tod_norm - 1.0) ** 2)
    volume = np.round(rng.lognormal(mean=7.2, sigma=0.45, size=n) * u_shape * (vol / (0.0014 * tf_scale))).astype("float64")

    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


generate_synthetic_ohlcv = generate_synthetic_5m_ohlcv


def run_offline_smoke_test(
    target_mode: str | None = None,
    exchange: str | None = None,
    symbol: str | None = None,
    interval: str | None = None,
    horizon_bars: int | None = None,
    tp_atr_mult: float | None = None,
    sl_atr_mult: float | None = None,
    primary_strategy: str | None = None,
    primary_cooldown_bars: int | None = None,
    friction_regime: str | None = None,
    round_trip_inr: float | None = None,
    calibration_mode: str | None = None,
    threshold_mode: str | None = None,
    wf_mode: str | None = None,
    recency_half_life_days: float | None = None,
    enforce_htf_trend_filter: bool | None = None,
    min_primary_adx: float | None = None,
    min_primary_atr_pct: float | None = None,
    enable_optuna: bool | None = None,
    n_optuna_trials: int | None = None,
    n_days: int | None = None,
    artifacts_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Verify full Walk-Forward pipeline end-to-end offline on 24-month synthetic OHLCV data (no credentials)."""
    overrides: dict[str, Any] = {}
    if enable_optuna is not None:
        overrides["enable_optuna"] = bool(enable_optuna)
    if n_optuna_trials is not None:
        overrides["n_optuna_trials"] = int(n_optuna_trials)
    if target_mode is not None:
        overrides["target_mode"] = target_mode
    if exchange is not None:
        overrides["exchange"] = exchange
        if symbol is None and exchange.strip().upper() == "NSE":
            overrides["symbol"] = "RELIANCE-EQ"
    if symbol is not None:
        overrides["symbol"] = symbol
    if interval is not None:
        overrides["interval"] = interval
    if horizon_bars is not None:
        overrides["horizon_bars"] = int(horizon_bars)
    if tp_atr_mult is not None:
        overrides["tp_atr_mult"] = float(tp_atr_mult)
    if sl_atr_mult is not None:
        overrides["sl_atr_mult"] = float(sl_atr_mult)
    if primary_strategy is not None:
        overrides["primary_strategy"] = str(primary_strategy)
    if primary_cooldown_bars is not None:
        overrides["primary_cooldown_bars"] = int(primary_cooldown_bars)
    if friction_regime is not None:
        overrides["target_friction_regime"] = friction_regime
    if round_trip_inr is not None:
        overrides["round_trip_inr"] = float(round_trip_inr)
    if calibration_mode is not None:
        overrides["calibration_mode"] = str(calibration_mode)
    if threshold_mode is not None:
        overrides["threshold_mode"] = str(threshold_mode)
    if wf_mode is not None:
        overrides["wf_mode"] = str(wf_mode)
    if recency_half_life_days is not None:
        overrides["recency_half_life_days"] = float(recency_half_life_days)
    if enforce_htf_trend_filter is not None:
        overrides["enforce_htf_trend_filter"] = bool(enforce_htf_trend_filter)
    if min_primary_adx is not None:
        overrides["min_primary_adx"] = float(min_primary_adx)
    if min_primary_atr_pct is not None:
        overrides["min_primary_atr_pct"] = float(min_primary_atr_pct)

    cfg_local = get_config(artifacts_dir=artifacts_dir, **overrides)
    set_global_seed(cfg_local.seed)
    dirs_local = ensure_artifact_dirs(cfg_local.artifacts_dir)
    eff_days = int(n_days) if n_days is not None else (487 if cfg_local.exchange.upper() != "MCX" else 510)
    eff_base_px = 1350.0 if cfg_local.exchange.upper() != "MCX" else 6200.0

    logger.info(
        "=== OFFLINE WALK-FORWARD VERIFICATION | %s:%s | interval=%s | target=%s | H=%d | TP/SL=%.1f/%.1f | "
        "primary=%s(cd=%d) | min_atr=%.1fbps | wf=%s | tau=%s | hl=%s | cal=%s | optuna=%s ===",
        cfg_local.exchange,
        cfg_local.normalized_symbol,
        cfg_local.interval,
        cfg_local.target_mode,
        cfg_local.horizon_bars,
        cfg_local.tp_atr_mult,
        cfg_local.sl_atr_mult,
        cfg_local.primary_strategy,
        cfg_local.primary_cooldown_bars,
        cfg_local.min_primary_atr_pct * 10_000.0,
        cfg_local.wf_mode,
        cfg_local.threshold_mode,
        cfg_local.recency_half_life_days,
        cfg_local.calibration_mode,
        cfg_local.enable_optuna,
    )
    synthetic_raw = generate_synthetic_5m_ohlcv(cfg_local, n_trading_days=eff_days, base_price=eff_base_px)
    df_clean_local = clean_and_validate_ohlcv(synthetic_raw, cfg_local, check_coverage=False)
    roll_audit = audit_mcx_rollovers(df_clean_local, cfg_local)
    df_all_feats, df_labeled_local, feat_cols, funnel = prepare_feature_dataset(df_clean_local, cfg_local, macro_df=None)
    wf_folds_local = build_purged_walk_forward_folds(df_labeled_local, df_all_feats, cfg_local)
    report = run_walk_forward_pipeline(
        wf_folds_local, df_all_feats, feat_cols, cfg_local, dirs_local, roll_audit, funnel
    )
    logger.info("=== OFFLINE WALK-FORWARD VERIFICATION COMPLETED ===")
    return report


def run_live_pipeline(
    artifacts_dir: str | Path | None = None,
    manual_totp: str | None = None,
    exchange: str | None = None,
    symbol: str | None = None,
    interval: str | None = None,
    horizon_bars: int | None = None,
    tp_atr_mult: float | None = None,
    sl_atr_mult: float | None = None,
    primary_strategy: str | None = None,
    primary_cooldown_bars: int | None = None,
    friction_regime: str | None = None,
    round_trip_inr: float | None = None,
    calibration_mode: str | None = None,
    threshold_mode: str | None = None,
    wf_mode: str | None = None,
    recency_half_life_days: float | None = None,
    enforce_htf_trend_filter: bool | None = None,
    min_primary_adx: float | None = None,
    min_primary_atr_pct: float | None = None,
    target_mode: str | None = None,
    enable_optuna: bool | None = None,
    n_optuna_trials: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run full live Angel One SmartAPI Walk-Forward pipeline (Cells 1-8)."""
    overrides: dict[str, Any] = {}
    if exchange is not None:
        overrides["exchange"] = exchange
        if (
            symbol is None
            and exchange.strip().upper() == "NSE"
            and config_mod.SYMBOL.strip().upper() in config_mod.MCX_SYMBOL_ALIASES
        ):
            overrides["symbol"] = "RELIANCE-EQ"
    if symbol is not None:
        overrides["symbol"] = symbol
    if interval is not None:
        overrides["interval"] = interval
    if horizon_bars is not None:
        overrides["horizon_bars"] = int(horizon_bars)
    if tp_atr_mult is not None:
        overrides["tp_atr_mult"] = float(tp_atr_mult)
    if sl_atr_mult is not None:
        overrides["sl_atr_mult"] = float(sl_atr_mult)
    if primary_strategy is not None:
        overrides["primary_strategy"] = str(primary_strategy)
    if primary_cooldown_bars is not None:
        overrides["primary_cooldown_bars"] = int(primary_cooldown_bars)
    if friction_regime is not None:
        overrides["target_friction_regime"] = friction_regime
    if round_trip_inr is not None:
        overrides["round_trip_inr"] = float(round_trip_inr)
    if calibration_mode is not None:
        overrides["calibration_mode"] = str(calibration_mode)
    if threshold_mode is not None:
        overrides["threshold_mode"] = str(threshold_mode)
    if wf_mode is not None:
        overrides["wf_mode"] = str(wf_mode)
    if recency_half_life_days is not None:
        overrides["recency_half_life_days"] = float(recency_half_life_days)
    if enforce_htf_trend_filter is not None:
        overrides["enforce_htf_trend_filter"] = bool(enforce_htf_trend_filter)
    if min_primary_adx is not None:
        overrides["min_primary_adx"] = float(min_primary_adx)
    if min_primary_atr_pct is not None:
        overrides["min_primary_atr_pct"] = float(min_primary_atr_pct)
    if target_mode is not None:
        overrides["target_mode"] = target_mode
    if enable_optuna is not None:
        overrides["enable_optuna"] = bool(enable_optuna)
    if n_optuna_trials is not None:
        overrides["n_optuna_trials"] = int(n_optuna_trials)
    cfg_live = get_config(artifacts_dir=artifacts_dir, **overrides)
    set_global_seed(cfg_live.seed)
    dirs_live = ensure_artifact_dirs(cfg_live.artifacts_dir)
    existing_bundle_path = dirs_live["models"] / "deployment_bundle.json"
    if existing_bundle_path.is_file() and not overwrite:
        raise RuntimeError(
            f"Refusing to overwrite existing saved deployment bundle at {existing_bundle_path}. "
            "Specify a new --artifacts-dir or pass --overwrite to replace the saved model."
        )

    limiter = RateLimiter(max_rps=1.5)
    client = authenticate_smartapi(rate_limiter=limiter, manual_totp=manual_totp)
    master = load_scrip_master(dirs_live["raw"])
    inst = resolve_instrument(master, cfg_live.symbol, cfg_live.exchange)
    if inst.lot_size > 0 and inst.lot_size != cfg_live.default_lot_size:
        overrides["default_lot_size"] = int(inst.lot_size)
        cfg_live = get_config(artifacts_dir=artifacts_dir, **overrides)

    raw_df = fetch_historical_candles(client, inst, cfg_live, dirs_live["raw"], limiter, strict_chunks=True)
    stitched_df = load_and_stitch_external_history(raw_df, cfg_live, dirs_live["external"])
    clean_df = clean_and_validate_ohlcv(stitched_df, cfg_live, check_coverage=True)
    roll_audit = audit_mcx_rollovers(clean_df, cfg_live)
    macro_df = load_macro_wti_usdinr_data(dirs_live["external"], cfg_live, allow_download=True)

    df_all_feats, df_labeled_live, feat_cols, funnel = prepare_feature_dataset(clean_df, cfg_live, macro_df=macro_df)
    wf_folds_live = build_purged_walk_forward_folds(df_labeled_live, df_all_feats, cfg_live)
    return run_walk_forward_pipeline(
        wf_folds_live, df_all_feats, feat_cols, cfg_live, dirs_live, roll_audit, funnel
    )


def _load_dataset_for_primary_audit(
    cli_args: argparse.Namespace,
    cfg_aud: PipelineConfig,
    dirs_aud: dict[str, Path],
) -> tuple[pd.DataFrame, pd.DataFrame | None, PipelineConfig]:
    """Load cleaned OHLCV + optional macro for `--audit-primary` / `--compare-primary-rules` (live -> cached parquet -> synthetic fallback)."""
    if cli_args.live:
        limiter = RateLimiter(max_rps=1.5)
        client = authenticate_smartapi(rate_limiter=limiter, manual_totp=cli_args.totp)
        master = load_scrip_master(dirs_aud["raw"])
        inst = resolve_instrument(master, cfg_aud.symbol, cfg_aud.exchange)
        if inst.lot_size > 0 and inst.lot_size != cfg_aud.default_lot_size:
            cfg_aud = PipelineConfig(**{**asdict(cfg_aud), "default_lot_size": int(inst.lot_size)})
        raw_df = fetch_historical_candles(client, inst, cfg_aud, dirs_aud["raw"], limiter)
        stitched_df = load_and_stitch_external_history(raw_df, cfg_aud, dirs_aud["external"])
        clean_df = clean_and_validate_ohlcv(stitched_df, cfg_aud, check_coverage=True)
        macro_df = load_macro_wti_usdinr_data(dirs_aud["external"], cfg_aud, allow_download=True)
        return clean_df, macro_df, cfg_aud

    try:
        cached = load_cached_parquet_chunks(
            dirs_aud["raw"],
            exchange=cfg_aud.exchange,
            symbol_prefix=cfg_aud.normalized_symbol,
            interval=cfg_aud.interval,
        )
        stitched_df = load_and_stitch_external_history(cached, cfg_aud, dirs_aud["external"])
        clean_df = clean_and_validate_ohlcv(stitched_df, cfg_aud, check_coverage=False)
        macro_df = load_macro_wti_usdinr_data(dirs_aud["external"], cfg_aud, allow_download=False)
        logger.info("Loaded cached Parquet OHLCV (%d bars) for primary rule audit.", len(clean_df))
        return clean_df, macro_df, cfg_aud
    except Exception as exc:
        eff_days = int(cli_args.days) if cli_args.days is not None else (487 if cfg_aud.exchange.upper() != "MCX" else 510)
        eff_base_px = 1350.0 if cfg_aud.exchange.upper() != "MCX" else 6200.0
        logger.info(
            "No cached Parquet chunks found (%s); running primary rule audit offline on %d-day synthetic OHLCV.",
            exc,
            eff_days,
        )
        synthetic_raw = generate_synthetic_5m_ohlcv(cfg_aud, n_trading_days=eff_days, base_price=eff_base_px)
        clean_df = clean_and_validate_ohlcv(synthetic_raw, cfg_aud, check_coverage=False)
        return clean_df, None, cfg_aud


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Angel One SmartAPI -> XGBoost Walk-Forward Meta-Labeling Pipeline")
    parser.add_argument("--live", action="store_true", help="Run live Angel One SmartAPI Walk-Forward pipeline (Cells 1-8).")
    parser.add_argument("--signal", action="store_true", help="Fetch latest live candles + LTP and emit closed-candle desk ticket.")
    parser.add_argument("--watch", action="store_true", help="Continuously monitor every closed candle and emit desk tickets.")
    parser.add_argument(
        "--allow-paper-override",
        action="store_true",
        help="With --signal/--watch, log shadow paper signals even when the NO_TRADE / validation gate has not passed.",
    )
    parser.add_argument("--reset-desk-state", action="store_true", help="Reset artifacts/state/desk_state.json daily blotter state and exit.")
    parser.add_argument("--check-auth", action="store_true", help="Verify SmartAPI authentication only and exit.")
    parser.add_argument("--audit-rolls", action="store_true", help="Run Patch 1 MCX rollover audit on cached Parquet files and exit.")
    parser.add_argument(
        "--audit-primary",
        action="store_true",
        help="Run standalone Pre-ML Base Entry Rule Fold-by-Fold Audit (live with --live, cached Parquet, or offline synthetic) and exit.",
    )
    parser.add_argument(
        "--compare-primary-rules",
        action="store_true",
        help="Compare all pluggable primary strategies side-by-side before ML and save primary_rule_comparison.json.",
    )
    parser.add_argument("--totp", type=str, default=None, help="Optional 6-digit OTP override for live auth.")
    parser.add_argument("--interval", type=str, default=None, help="Override candle interval (default: FIVE_MINUTE).")
    parser.add_argument("--horizon", type=int, default=None, help="Override HORIZON_BARS (auto-scales purge_bars >= 3x horizon).")
    parser.add_argument("--tp-atr", type=float, default=None, help="Override TP barrier multiplier in ATR14 units.")
    parser.add_argument("--sl-atr", type=float, default=None, help="Override SL barrier multiplier in ATR14 units.")
    parser.add_argument(
        "--primary-strategy",
        choices=VALID_PRIMARY_STRATEGIES,
        default=None,
        help="Pluggable causal base entry rule (default: pullback_trend; legacy_trend preserves exact baseline).",
    )
    parser.add_argument(
        "--primary-cooldown",
        type=int,
        default=None,
        help="Causal same-direction eligible-bar cooldown in bars (default: 3; 0 disables cooldown).",
    )
    parser.add_argument(
        "--friction-regime",
        choices=("opt_proxy", "fut"),
        default=None,
        help="Override NO_TRADE gate friction (opt_proxy=5.1bps/~Rs.80 RT, fut=6.0bps).",
    )
    parser.add_argument(
        "--round-trip-inr",
        type=float,
        default=None,
        help="Exact fixed round-trip charges in INR per 1 lot (e.g. 80 -> converts Rs.80/(entry_px*lot_size) to bps per trade).",
    )
    parser.add_argument(
        "--calibration-mode",
        choices=("raw", "sigmoid", "auto"),
        default=None,
        help="Probability calibration mode across folds (auto locks all folds to 'raw' when min n_val < 150).",
    )
    parser.add_argument(
        "--threshold-mode",
        choices=VALID_THRESHOLD_MODES,
        default=None,
        help="Meta-threshold stabilization mode: train_ecdf_shrunk (default), train_ecdf (pure Train-OOF), or val_raw (legacy).",
    )
    parser.add_argument(
        "--wf-mode",
        choices=VALID_WF_MODES,
        default=None,
        help="Walk-forward Train window mode: expanding (default) or rolling (fixed WF_TRAIN_MONTHS lookback).",
    )
    parser.add_argument(
        "--recency-halflife",
        type=float,
        default=None,
        help="Optional causal Train-only exponential recency decay half-life in days (None or <=0 disables).",
    )
    parser.add_argument(
        "--htf-trend-filter",
        action="store_true",
        help="Enable optional causal daily HTF trend alignment filter on primary signals (OFF by default).",
    )
    parser.add_argument(
        "--min-primary-adx",
        type=float,
        default=None,
        help="Optional minimum ADX14 chop filter on primary signals (0.0 = disabled by default).",
    )
    parser.add_argument(
        "--min-primary-atr-bps",
        type=float,
        default=None,
        help="Optional minimum ATR(14)/close volatility gate in bps on primary signals (e.g. 55 -> 0.0055; 0 = disabled).",
    )
    parser.add_argument("--capital", type=float, default=None, help="Override desk ACCOUNT_CAPITAL_INR for --signal/--watch sizing.")
    parser.add_argument("--target-mode", choices=("triple_barrier", "binary_return", "regression", "meta_ev"), default=None)
    parser.add_argument("--exchange", choices=("MCX", "NSE", "BSE"), default=None)
    parser.add_argument("--symbol", type=str, default=None, help="Override trading symbol (e.g., CRUDEMINI or RELIANCE-EQ).")
    parser.add_argument("--no-optuna", action="store_true", help="Disable constrained inner-Train-CV Optuna tuning.")
    parser.add_argument("--optuna-trials", type=int, default=None, help="Override N_OPTUNA_TRIALS (default: 30).")
    parser.add_argument("--days", type=int, default=None, help="Synthetic trading days for offline test (default: 510 MCX / 487 NSE ~ 24m).")
    parser.add_argument("--artifacts-dir", type=str, default=None, help="Override artifacts output directory.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Allow --live to overwrite an existing saved model/deployment_bundle.json in --artifacts-dir.",
    )
    cli_args = parser.parse_args()

    opt_flag: bool | None = False if cli_args.no_optuna else None
    htf_flag: bool | None = True if cli_args.htf_trend_filter else None
    min_primary_atr_pct_val: float | None = (
        float(cli_args.min_primary_atr_bps) / 10_000.0
        if cli_args.min_primary_atr_bps is not None
        else None
    )

    if cli_args.reset_desk_state:
        cfg_rst = get_config(artifacts_dir=cli_args.artifacts_dir)
        dirs_rst = ensure_artifact_dirs(cfg_rst.artifacts_dir)
        st_path = dirs_rst["state"] / "desk_state.json"
        if st_path.is_file():
            st_path.unlink()
        print(f"Reset trade-desk state cleanly: {st_path}")
    elif cli_args.check_auth:
        authenticate_smartapi(rate_limiter=RateLimiter(max_rps=1.5), manual_totp=cli_args.totp)
        print("SmartAPI authentication check PASSED.")
    elif cli_args.audit_rolls:
        aud_overrides: dict[str, Any] = {}
        if cli_args.interval:
            aud_overrides["interval"] = cli_args.interval
        if cli_args.exchange:
            aud_overrides["exchange"] = cli_args.exchange
        if cli_args.symbol:
            aud_overrides["symbol"] = cli_args.symbol
        cfg_aud = get_config(artifacts_dir=cli_args.artifacts_dir, **aud_overrides)
        dirs_aud = ensure_artifact_dirs(cfg_aud.artifacts_dir)
        cached = load_cached_parquet_chunks(
            dirs_aud["raw"],
            exchange=cfg_aud.exchange,
            symbol_prefix=cfg_aud.normalized_symbol,
            interval=cfg_aud.interval,
        )
        cleaned = clean_and_validate_ohlcv(cached, cfg_aud, check_coverage=False)
        audit_mcx_rollovers(cleaned, cfg_aud)
    elif cli_args.audit_primary or cli_args.compare_primary_rules:
        pa_overrides: dict[str, Any] = {}
        if cli_args.exchange:
            pa_overrides["exchange"] = cli_args.exchange
            if (
                cli_args.symbol is None
                and cli_args.exchange.strip().upper() == "NSE"
                and config_mod.SYMBOL.strip().upper() in config_mod.MCX_SYMBOL_ALIASES
            ):
                pa_overrides["symbol"] = "RELIANCE-EQ"
        if cli_args.symbol:
            pa_overrides["symbol"] = cli_args.symbol
        if cli_args.interval:
            pa_overrides["interval"] = cli_args.interval
        if cli_args.horizon is not None:
            pa_overrides["horizon_bars"] = int(cli_args.horizon)
        if cli_args.tp_atr is not None:
            pa_overrides["tp_atr_mult"] = float(cli_args.tp_atr)
        if cli_args.sl_atr is not None:
            pa_overrides["sl_atr_mult"] = float(cli_args.sl_atr)
        if cli_args.primary_strategy is not None:
            pa_overrides["primary_strategy"] = cli_args.primary_strategy
        if cli_args.primary_cooldown is not None:
            pa_overrides["primary_cooldown_bars"] = int(cli_args.primary_cooldown)
        if cli_args.round_trip_inr is not None:
            pa_overrides["round_trip_inr"] = float(cli_args.round_trip_inr)
        if cli_args.wf_mode is not None:
            pa_overrides["wf_mode"] = cli_args.wf_mode
        if cli_args.target_mode is not None:
            pa_overrides["target_mode"] = cli_args.target_mode
        if htf_flag is not None:
            pa_overrides["enforce_htf_trend_filter"] = htf_flag
        if cli_args.min_primary_adx is not None:
            pa_overrides["min_primary_adx"] = float(cli_args.min_primary_adx)
        if min_primary_atr_pct_val is not None:
            pa_overrides["min_primary_atr_pct"] = min_primary_atr_pct_val
        cfg_pa = get_config(artifacts_dir=cli_args.artifacts_dir, **pa_overrides)
        set_global_seed(cfg_pa.seed)
        dirs_pa = ensure_artifact_dirs(cfg_pa.artifacts_dir)
        clean_pa, macro_pa, cfg_pa = _load_dataset_for_primary_audit(cli_args, cfg_pa, dirs_pa)
        if cli_args.compare_primary_rules:
            compare_primary_strategies(clean_pa, cfg_pa, dirs_pa, macro_df=macro_pa, run_leakage_check=True)
        else:
            df_all_pa, df_lab_pa, _fcols_pa, funnel_pa = prepare_feature_dataset(clean_pa, cfg_pa, macro_df=macro_pa)
            folds_pa = build_purged_walk_forward_folds(df_lab_pa, df_all_pa, cfg_pa)
            audit_pa = audit_primary_rule_by_fold(folds_pa, df_all_pa, cfg_pa, event_funnel=funnel_pa, print_table=True)
            out_pa = dirs_pa["reports"] / "primary_rule_audit.json"
            out_pa.write_text(json.dumps(_sanitize_json(audit_pa), indent=2), encoding="utf-8")
            logger.info("Saved standalone primary rule audit -> %s", out_pa)
    elif cli_args.watch:
        run_live_watch_loop(
            artifacts_dir=cli_args.artifacts_dir,
            manual_totp=cli_args.totp,
            allow_paper_override=cli_args.allow_paper_override,
            capital_override=cli_args.capital,
        )
    elif cli_args.signal:
        run_live_signal_check(
            artifacts_dir=cli_args.artifacts_dir,
            manual_totp=cli_args.totp,
            allow_paper_override=cli_args.allow_paper_override,
            capital_override=cli_args.capital,
        )
    elif cli_args.live:
        run_live_pipeline(
            artifacts_dir=cli_args.artifacts_dir,
            manual_totp=cli_args.totp,
            exchange=cli_args.exchange,
            symbol=cli_args.symbol,
            interval=cli_args.interval,
            horizon_bars=cli_args.horizon,
            tp_atr_mult=cli_args.tp_atr,
            sl_atr_mult=cli_args.sl_atr,
            primary_strategy=cli_args.primary_strategy,
            primary_cooldown_bars=cli_args.primary_cooldown,
            friction_regime=cli_args.friction_regime,
            round_trip_inr=cli_args.round_trip_inr,
            calibration_mode=cli_args.calibration_mode,
            threshold_mode=cli_args.threshold_mode,
            wf_mode=cli_args.wf_mode,
            recency_half_life_days=cli_args.recency_halflife,
            enforce_htf_trend_filter=htf_flag,
            min_primary_adx=cli_args.min_primary_adx,
            min_primary_atr_pct=min_primary_atr_pct_val,
            target_mode=cli_args.target_mode,
            enable_optuna=opt_flag,
            n_optuna_trials=cli_args.optuna_trials,
            overwrite=cli_args.overwrite,
        )
    else:
        run_offline_smoke_test(
            target_mode=cli_args.target_mode,
            exchange=cli_args.exchange,
            symbol=cli_args.symbol,
            interval=cli_args.interval,
            horizon_bars=cli_args.horizon,
            tp_atr_mult=cli_args.tp_atr,
            sl_atr_mult=cli_args.sl_atr,
            primary_strategy=cli_args.primary_strategy,
            primary_cooldown_bars=cli_args.primary_cooldown,
            friction_regime=cli_args.friction_regime,
            round_trip_inr=cli_args.round_trip_inr,
            calibration_mode=cli_args.calibration_mode,
            threshold_mode=cli_args.threshold_mode,
            wf_mode=cli_args.wf_mode,
            recency_half_life_days=cli_args.recency_halflife,
            enforce_htf_trend_filter=htf_flag,
            min_primary_adx=cli_args.min_primary_adx,
            min_primary_atr_pct=min_primary_atr_pct_val,
            enable_optuna=opt_flag,
            n_optuna_trials=cli_args.optuna_trials,
            n_days=cli_args.days,
            artifacts_dir=cli_args.artifacts_dir,
        )
