"""Configuration, credentials, MCX expiry/EIA calendars, session rules, and runtime helpers for angelone-xgb.

Edit the user-facing constants at the top of this file before running `model/pipeline.py`
locally or in Google Colab.
"""

from __future__ import annotations

import base64
import ctypes
import importlib.util
import logging
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Literal
from urllib.parse import parse_qs, urlparse
from zoneinfo import ZoneInfo

# =============================================================================
# USER-EDITABLE CONFIGURATION (MCX CRUDEOILM 5-Minute Walk-Forward Pipeline)
# =============================================================================
SYMBOL: str = "CRUDEMINI"            # MCX "CRUDEMINI" -> "CRUDEOILM"; or NSE e.g. "RELIANCE-EQ"
EXCHANGE: str = "MCX"                # "MCX", "NSE", or "BSE"
LOOKBACK: str = "2y"                 # "6m" (180 days) or "2y" (730 days)
INTERVAL: str = "FIVE_MINUTE"        # Default: 5-minute candles (override via --interval FIFTEEN_MINUTE / THIRTY_MINUTE)
CHUNK_DAYS: int = 90                 # Safe window under SmartAPI limits (5m supports up to 90d, 15m up to 180d)

# Patch 2 & 3: Strict Binary Side-Aware Triple-Barrier Meta-Labeling Configuration
TARGET_MODE: str = "triple_barrier"  # "triple_barrier" (y=1 strictly iff net-of-fee TP hit before SL), "regression", "binary_return", or "meta_ev"
HORIZON_BARS: int = 12               # 12 x 5m = 60 min (completes pre-close from 17:30-22:15 DST / 22:30 Std IST)
TP_ATR_MULT: float = 2.0             # Take-profit barrier multiple of ATR(14) (net of RT friction)
SL_ATR_MULT: float = 1.5             # Stop-loss barrier multiple of ATR(14)
PRIMARY_STRATEGY: str = "pullback_trend"  # Pluggable causal base rule: "pullback_trend" (default), "legacy_trend", "squeeze_breakout", "regime_adaptive"
VALID_PRIMARY_STRATEGIES: tuple[str, ...] = ("legacy_trend", "pullback_trend", "squeeze_breakout", "regime_adaptive")
PRIMARY_COOLDOWN_BARS: int = 3       # Causal same-direction eligible-bar deduplication cooldown (0 = off)
ENFORCE_HTF_TREND_FILTER: bool = False  # Optional causal daily HTF trend alignment filter (off by default to preserve baseline sample size)
MIN_PRIMARY_ADX: float = 0.0         # Optional ADX(14) chop filter in primary signal (0.0 = off; e.g. 18.0 to A/B test)
MIN_PRIMARY_ATR_PCT: float = 0.0     # Optional min ATR(14)/close volatility gate in primary signal (0.0 = off; e.g. 0.0055 for 55 bps)

# Patch 1B & 4: Causal Roll Adjustment, Overlap Window, EIA Blackout & Macro Parity (MCX)
APPLY_CAUSAL_MCX_ROLL_ADJUSTMENT: bool = True  # Causally ratio-adjust raw-stitched MCX expiry jumps (-447 bps observed)
ENFORCE_OVERLAP_MASK: bool = True    # Restrict MCX entries to active Europe/NY-MCX overlap (full-day warmup kept)
ENFORCE_EIA_BLACKOUT: bool = True    # Mask +/-15m around EIA Weekly Petroleum Status Report (ET holiday-aware)
ENABLE_MACRO_PARITY_FEATURES: bool = True      # Optional lag-aligned NYMEX CL=F + USDINR=X parity (MCX only; skips gracefully offline)

# Patch 5: Feature Pruning, Sign-Consistency Filter, Small-N Effective-N Cap & Constrained Train-Only Optuna Defaults
PRUNE_CORR_THRESHOLD: float = 0.85   # Train-only collinearity clustering threshold |rho|
PRUNED_FEATURE_MIN: int = 5          # Minimum orthogonal features retained per fold (small-N anti-overfit cap)
PRUNED_FEATURE_MAX: int = 8          # Maximum orthogonal features retained per fold (small-N anti-overfit cap)
SIGN_CONSISTENCY_MIN_FOLDS: int = 3  # Min inner Train-CV sub-folds (out of 5) with consistent Spearman sign
SMALL_N_EFF_THRESHOLD: float = 600.0 # Trigger small-N anti-overfitting caps when train_eff_weighted_n < 600
USE_SAMPLE_UNIQUENESS: bool = True   # Lopez de Prado average sample-uniqueness weights (normalized mean=1 per Train fold)
RECENCY_HALF_LIFE_DAYS: float | None = None  # Optional causal Train-only exponential recency decay half-life in days (None or <=0 = disabled)
ENABLE_OPTUNA: bool = True           # Constrained inner-Train-CV Optuna tuning (strictly zero Val/Test access)
RUN_OPTUNA: bool = ENABLE_OPTUNA     # Backwards-compatible alias
N_OPTUNA_TRIALS: int = 30

# Patch 6 & 7: Consistent Calibration Mode, Threshold Stabilization, Purged Walk-Forward Validation & Live-Shadow Boundary
CALIBRATION_MODE: str = "auto"       # "raw", "sigmoid", or "auto" (auto locks all folds to "raw" when min n_val < 150)
SMALL_N_VAL_RAW_CALIBRATION_THRESHOLD: int = 150  # Lock raw probabilities across small-N folds to prevent mixed-calibration skew
THRESHOLD_MODE: str = "train_ecdf_shrunk"  # "train_ecdf_shrunk" (default), "train_ecdf", or "val_raw" (legacy)
VALID_THRESHOLD_MODES: tuple[str, ...] = ("train_ecdf_shrunk", "train_ecdf", "val_raw")
WF_MODE: str = "expanding"           # "expanding" (default) or "rolling" (fixed WF_TRAIN_MONTHS lookback)
VALID_WF_MODES: tuple[str, ...] = ("expanding", "rolling")
WF_N_FOLDS: int = 5                  # 4-5 expanding/rolling Walk-Forward folds across 24m history
WF_TRAIN_MONTHS: int = 12            # Initial expanding (or fixed rolling) Train window (months)
WF_VAL_MONTHS: int = 2               # Calibration / threshold / NO_TRADE gate window (months)
WF_TEST_MONTHS: int = 2              # Untouched OOS Test window per fold (months)
TRAIN_RATIO: float = 0.70            # Fallback static ratio metadata
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15
PURGE_BARS: int = 36                 # Embargo gap at every Train/Val and Val/Test boundary (3x horizon)
LIVE_SHADOW_START_DATE: str = "2026-12-01"  # Strictly reserved untouched live-shadow boundary

# Patch 8: Dual Friction Regimes, INR Round-Trip Fee Support, Trade Caps & Option DTE Mask (No Black-76 Yet)
FRICTION_BPS_ONEWAY_FUT: float = 6.0        # 12.0 bps round-trip linear futures baseline (4 cost + 2 slip)
FRICTION_BPS_ONEWAY_OPT_PROXY: float = 5.1  # 10.2 bps round-trip (~Rs.80 RT on 1 lot MCX CRUDEOILM @ Rs.78,000 notional)
ROUND_TRIP_INR: float | None = None         # Optional exact INR round-trip fee per lot (e.g. 80.0 -> 80 / (entry_px * lot_size))
TARGET_FRICTION_REGIME: str = "opt_proxy"   # "fut" (6.0 bps) or "opt_proxy" (5.1 bps / --round-trip-inr) for NO_TRADE gate
COST_BPS: float = 4.0                       # Linear futures brokerage + statutory charges (bps one-way)
SLIPPAGE_BPS: float = 2.0                   # Linear futures spread + slippage (bps one-way)
MAX_TRADES_PER_DAY: int = 2                 # Daily trade cap (1-2 realistic intraday trades/session)
ENFORCE_OPTION_DTE_MASK: bool = True        # Block entries when business days to option expiry < MIN_OPTION_DTE_DAYS
MIN_OPTION_DTE_DAYS: int = 5                # Minimum trading days to MCX Crude Mini option expiry

# Real Trade-Desk Position Sizing, Slippage & Circuit-Breaker Guardrails (`--signal` / `--watch`)
ACCOUNT_CAPITAL_INR: float = 100_000.0      # Desk trading capital in INR (override via `--capital`)
RISK_PER_TRADE_PCT: float = 1.5             # Max % of capital risked to SL per trade
MAX_DAILY_LOSS_PCT: float = 3.0             # Hard daily drawdown circuit breaker (% of capital)
MAX_ENTRY_SLIPPAGE_BPS: float = 15.0        # Abort entry if live LTP drifted > 15 bps from closed-candle close
MIN_FUTURES_ROLL_DTE_DAYS: int = 2          # Block new entries/labels <= 2 business days before contract expiry
DEFAULT_LOT_SIZE: int = 10                  # MCX CRUDEOILM = 10 barrels/lot (overridden live from Scrip Master)

# Patch 1 & Safeguards
DISCONTINUITY_MAX_BAR_JUMP: float = 0.12    # Equity/non-MCX single-bar |log ret| guard
DISCONTINUITY_MAX_GAP_JUMP: float = 0.18    # Equity/non-MCX session-gap |log ret| guard (splits/bonuses)
REQUIRE_POSITIVE_VAL_EDGE: bool = True      # Mandatory NO_TRADE gate if Val net expectancy <= 0
SEED: int = 42

# =============================================================================
# CONSTANTS, ALIASES, MCX ROLL CALENDAR & EXCHANGE SESSION RULES
# =============================================================================
IST_TZ_NAME: str = "Asia/Kolkata"
NY_TZ_NAME: str = "America/New_York"
IST_TZ: ZoneInfo = ZoneInfo(IST_TZ_NAME)
NY_TZ: ZoneInfo = ZoneInfo(NY_TZ_NAME)

SCRIP_MASTER_URL: str = (
    "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json"
)

LOOKBACK_DAYS_MAP: dict[str, int] = {
    "6m": 180,
    "2y": 730,
}

INTERVAL_MINUTES_MAP: dict[str, int] = {
    "ONE_MINUTE": 1,
    "THREE_MINUTE": 3,
    "FIVE_MINUTE": 5,
    "TEN_MINUTE": 10,
    "FIFTEEN_MINUTE": 15,
    "THIRTY_MINUTE": 30,
    "ONE_HOUR": 60,
    "ONE_DAY": 375,
}

# Angel One SmartAPI per-request max calendar days by candle interval
INTERVAL_MAX_CHUNK_DAYS: dict[str, int] = {
    "ONE_MINUTE": 30,
    "THREE_MINUTE": 60,
    "FIVE_MINUTE": 90,
    "TEN_MINUTE": 90,
    "FIFTEEN_MINUTE": 180,
    "THIRTY_MINUTE": 180,
    "ONE_HOUR": 365,
    "ONE_DAY": 2000,
}

MCX_SYMBOL_ALIASES: dict[str, str] = {
    "CRUDEMINI": "CRUDEOILM",
    "CRUDEOILMINI": "CRUDEOILM",
    "CRUDE": "CRUDEOIL",
    "GOLDM": "GOLDM",
    "GOLDMINI": "GOLDM",
    "SILVERM": "SILVERM",
    "SILVERMINI": "SILVERM",
    "NATGASMINI": "NATGASMINI",
}

# Explicit MCX Crude Oil Mini (CRUDEOILM) monthly futures expiry / roll calendar (ISO YYYY-MM-DD)
MCX_ROLL_DATES: tuple[str, ...] = (
    # 2024
    "2024-01-19", "2024-02-16", "2024-03-19", "2024-04-19",
    "2024-05-20", "2024-06-19", "2024-07-19", "2024-08-19",
    "2024-09-19", "2024-10-21", "2024-11-19", "2024-12-19",
    # 2025
    "2025-01-17", "2025-02-19", "2025-03-19", "2025-04-21",
    "2025-05-19", "2025-06-19", "2025-07-21", "2025-08-19",
    "2025-09-19", "2025-10-20", "2025-11-19", "2025-12-18",
    # 2026 (exact MCX Crude Oil Mini expiry calendar)
    "2026-01-16", "2026-02-19", "2026-03-19", "2026-04-20",
    "2026-05-18", "2026-06-18", "2026-07-20", "2026-08-19",
    "2026-09-21", "2026-10-19", "2026-11-19", "2026-12-18",
    # 2027 (live-shadow buffer)
    "2027-01-19", "2027-02-19", "2027-03-19",
)


def _subtract_business_days(d: date, n_days: int) -> date:
    """Subtract `n_days` weekday business days from date `d`."""
    cur = d
    rem = n_days
    while rem > 0:
        cur -= timedelta(days=1)
        if cur.weekday() < 5:
            rem -= 1
    return cur


def get_mcx_roll_dates() -> tuple[date, ...]:
    """Return sorted `datetime.date` objects for MCX Crude Oil Mini futures expiry dates."""
    return tuple(sorted(date.fromisoformat(s) for s in MCX_ROLL_DATES))


def get_mcx_option_expiry_dates() -> tuple[date, ...]:
    """Return MCX Crude Mini option expiry dates (2 business days prior to futures expiry)."""
    return tuple(_subtract_business_days(d, 2) for d in get_mcx_roll_dates())


def business_days_between(start_d: date, end_d: date) -> int:
    """Count weekday business days strictly from `start_d` up to `end_d` (0 if start_d >= end_d)."""
    if start_d >= end_d:
        return 0
    cur = start_d
    count = 0
    while cur < end_d:
        cur += timedelta(days=1)
        if cur.weekday() < 5:
            count += 1
    return count


def _nth_weekday_of_month(year: int, month: int, weekday: int, nth: int) -> date:
    """Return the `nth` (1-indexed) occurrence of `weekday` (0=Mon..6=Sun) in `(year, month)`."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (nth - 1))


def _last_weekday_of_month(year: int, month: int, weekday: int) -> date:
    """Return the last occurrence of `weekday` (0=Mon..6=Sun) in `(year, month)`."""
    next_month = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    last_day = next_month - timedelta(days=1)
    offset = (last_day.weekday() - weekday) % 7
    return last_day - timedelta(days=offset)


def _observed_us_holiday(d: date) -> date:
    """Apply US federal holiday weekend-observation rule (Sat -> Fri, Sun -> Mon)."""
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def get_us_eia_shift_holidays(year: int) -> set[date]:
    """Return US federal/NYMEX holidays in `year` that shift the Wednesday EIA report to Thursday.

    EIA Weekly Petroleum Status Report shifts from Wednesday 10:30 AM ET to Thursday
    (10:30/11:00 AM ET) whenever a US federal holiday falls on Monday, Tuesday, or Wednesday
    of that release week (New Year's Day, MLK Day, Presidents' Day, Memorial Day, Juneteenth,
    Independence Day, Labor Day, Columbus/Indigenous Peoples' Day, Veterans Day, Christmas).
    """
    fixed_observed = [
        _observed_us_holiday(date(year, 1, 1)),    # New Year's Day
        _observed_us_holiday(date(year, 6, 19)),   # Juneteenth
        _observed_us_holiday(date(year, 7, 4)),    # Independence Day
        _observed_us_holiday(date(year, 11, 11)),  # Veterans Day
        _observed_us_holiday(date(year, 12, 25)),  # Christmas Day
    ]
    monday_holidays = [
        _nth_weekday_of_month(year, 1, 0, 3),      # MLK Day (3rd Mon Jan)
        _nth_weekday_of_month(year, 2, 0, 3),      # Presidents' Day (3rd Mon Feb)
        _last_weekday_of_month(year, 5, 0),        # Memorial Day (last Mon May)
        _nth_weekday_of_month(year, 9, 0, 1),      # Labor Day (1st Mon Sep)
        _nth_weekday_of_month(year, 10, 0, 2),     # Columbus / Indigenous Peoples' Day (2nd Mon Oct)
    ]
    return set(fixed_observed + monday_holidays)


@dataclass(frozen=True)
class ExchangeSessionRule:
    """Trading session metadata for an Indian exchange (IST)."""

    exchange: str
    open_time: time
    close_time_summer: time
    close_time_winter: time
    trading_days_per_year: int
    avg_session_minutes: int
    uses_us_dst_close: bool = False

    def is_us_dst(self, session_date: date) -> bool:
        """Return True if US Daylight Saving Time is active on `session_date`."""
        ny_noon = datetime(
            session_date.year, session_date.month, session_date.day, 12, 0, tzinfo=NY_TZ
        )
        dst_offset = ny_noon.dst()
        return dst_offset is not None and dst_offset != timedelta(0)

    def close_time_for_date(self, session_date: date) -> time:
        """Return exact IST close time for `session_date` (DST-aware for MCX)."""
        if not self.uses_us_dst_close:
            return self.close_time_summer
        return self.close_time_summer if self.is_us_dst(session_date) else self.close_time_winter

    def overlap_window_for_date(
        self,
        session_date: date,
        interval_minutes: int = 15,
        horizon_bars: int = 12,
    ) -> tuple[time, time]:
        """Return active entry overlap window (IST) ensuring an H-bar trade completes pre-close."""
        close_t = self.close_time_for_date(session_date)
        close_dt = datetime.combine(session_date, close_t, tzinfo=IST_TZ)
        # Signal at bar i enters at bar i+1 and exits by close of bar i+H
        buffer_mins = (horizon_bars + 1) * interval_minutes
        latest_end_dt = close_dt - timedelta(minutes=buffer_mins)

        if self.exchange == "MCX":
            if interval_minutes <= 5:
                cap_t = time(22, 15) if self.is_us_dst(session_date) else time(22, 30)
                start_t = time(17, 30)
            else:
                # 15m+ candles: full London/Europe + NYMEX overlap (skip dead 09:00-13:30 IST Asian chop)
                cap_t = time(20, 15) if self.is_us_dst(session_date) else time(20, 30)
                start_t = time(13, 30)
            end_t = min(latest_end_dt.time(), cap_t)
            return start_t, max(start_t, end_t)

        start_t = time(9, 30) if interval_minutes >= 15 else time(9, 25)
        cap_t = time(14, 25)
        end_t = min(latest_end_dt.time(), cap_t)
        return start_t, max(start_t, end_t)

    def bars_per_day(self, interval_minutes: int = 5) -> int:
        """Return approximate number of intraday bars per session."""
        return max(1, self.avg_session_minutes // interval_minutes)

    def bars_per_year(self, interval_minutes: int = 5) -> int:
        """Return approximate number of intraday bars per trading year."""
        return self.trading_days_per_year * self.bars_per_day(interval_minutes)


EXCHANGE_SESSION_RULES: dict[str, ExchangeSessionRule] = {
    "NSE": ExchangeSessionRule(
        exchange="NSE",
        open_time=time(9, 15),
        close_time_summer=time(15, 30),
        close_time_winter=time(15, 30),
        trading_days_per_year=252,
        avg_session_minutes=375,
        uses_us_dst_close=False,
    ),
    "BSE": ExchangeSessionRule(
        exchange="BSE",
        open_time=time(9, 15),
        close_time_summer=time(15, 30),
        close_time_winter=time(15, 30),
        trading_days_per_year=252,
        avg_session_minutes=375,
        uses_us_dst_close=False,
    ),
    "MCX": ExchangeSessionRule(
        exchange="MCX",
        open_time=time(9, 0),
        close_time_summer=time(23, 30),  # US Daylight Saving Time
        close_time_winter=time(23, 55),  # US Standard Time
        trading_days_per_year=255,
        avg_session_minutes=880,
        uses_us_dst_close=True,
    ),
}


# =============================================================================
# RUNTIME DETECTION, PATHS & CREDENTIALS
# =============================================================================
def is_colab() -> bool:
    """Return True when running inside a Google Colab runtime."""
    if "google.colab" in sys.modules:
        return True
    try:
        return importlib.util.find_spec("google.colab") is not None
    except ModuleNotFoundError:
        return False


def detect_device() -> Literal["cuda", "cpu"]:
    """Auto-detect CUDA GPU availability without requiring PyTorch."""
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is not None:
        try:
            res = subprocess.run(
                [nvidia_smi, "-L"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if res.returncode == 0 and "GPU " in res.stdout:
                return "cuda"
        except Exception:
            pass

    for lib_name in ("libcuda.so.1", "libcuda.so", "nvcuda.dll"):
        try:
            libcuda = ctypes.CDLL(lib_name)
            if libcuda.cuInit(0) == 0:
                count = ctypes.c_int(0)
                if libcuda.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value > 0:
                    return "cuda"
        except Exception:
            continue

    return "cpu"


def get_artifacts_dir(override: str | Path | None = None) -> Path:
    """Resolve artifacts root: Google Drive in Colab, else `./artifacts` locally."""
    if override is not None:
        return Path(override)

    env_override = os.environ.get("ANGELONE_ARTIFACTS_DIR")
    if env_override:
        return Path(env_override)

    if is_colab():
        drive_root = Path("/content/drive/MyDrive")
        if not drive_root.exists():
            logging.getLogger(__name__).warning(
                "Google Colab detected, but Google Drive is not mounted at %s. "
                "Mount Drive (`from google.colab import drive; drive.mount('/content/drive')`) "
                "before running to persist outputs.",
                drive_root,
            )
        return drive_root / "angelone_xgb" / "artifacts"

    return Path("./artifacts")


def ensure_artifact_dirs(artifacts_root: str | Path | None = None) -> dict[str, Path]:
    """Create and return standard artifact subdirectories."""
    root = Path(artifacts_root) if artifacts_root is not None else get_artifacts_dir()
    dirs: dict[str, Path] = {
        "root": root,
        "raw": root / "raw",
        "external": root / "external",
        "models": root / "models",
        "reports": root / "reports",
        "state": root / "state",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


@dataclass(frozen=True)
class AngelCredentials:
    """Container for Angel One SmartAPI credentials with redacted string representations."""

    api_key: str
    client_id: str
    pin: str
    totp_secret: str

    def __repr__(self) -> str:
        return (
            "AngelCredentials(api_key='***', client_id='***', "
            "pin='***', totp_secret='***')"
        )

    def __str__(self) -> str:
        return self.__repr__()


def _clean_secret_value(raw: str) -> str:
    """Strip surrounding whitespace and matching single/double quotes from a secret string."""
    val = str(raw).strip()
    while len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        val = val[1:-1].strip()
    return val


def _parse_dotenv_file(dotenv_path: Path) -> dict[str, str]:
    """Minimal, dependency-free `.env` key=value parser (handles quotes & inline comments)."""
    parsed: dict[str, str] = {}
    if not dotenv_path.is_file():
        return parsed
    try:
        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if value and value[0] in ("'", '"'):
                quote_char = value[0]
                end_idx = value.find(quote_char, 1)
                if end_idx != -1:
                    value = value[1:end_idx]
                else:
                    value = _clean_secret_value(value)
            elif " #" in value:
                value = value.split(" #", 1)[0].strip()
            value = _clean_secret_value(value)
            if key:
                parsed[key] = value
    except OSError:
        return {}
    return parsed


def normalize_totp_secret(raw_secret: str) -> str:
    """Normalize and validate an RFC 4648 Base32 TOTP secret (supports raw keys & `otpauth://` URIs).

    Never logs or echoes the secret value in error messages.
    """
    candidate = _clean_secret_value(raw_secret)
    if candidate.lower().startswith("otpauth://"):
        qs = parse_qs(urlparse(candidate).query)
        extracted = (qs.get("secret") or [""])[0]
        candidate = _clean_secret_value(extracted)

    compact = re.sub(r"[\s-]+", "", candidate)
    if compact.isdigit() and len(compact) in (6, 8):
        raise ValueError(
            "ANGEL_TOTP_SECRET looks like a temporary 6/8-digit OTP code rather than the "
            "permanent Base32 TOTP secret key. Generate/copy the Base32 secret (A-Z, 2-7) "
            "shown below the QR code at https://smartapi.angelbroking.com/enable-totp."
        )

    cleaned = compact.upper()
    if not cleaned:
        raise ValueError("ANGEL_TOTP_SECRET is empty after sanitization.")

    pad_len = (-len(cleaned)) % 8
    padded = cleaned + ("=" * pad_len)
    try:
        base64.b32decode(padded, casefold=False)
    except Exception as exc:
        raise ValueError(
            f"ANGEL_TOTP_SECRET is not valid RFC 4648 Base32 (length={len(cleaned)}). "
            "Expected only characters A-Z and 2-7 (no 0, 1, 8, 9, or special symbols). "
            "Copy the permanent TOTP secret key from https://smartapi.angelbroking.com/enable-totp "
            "(not a 6-digit OTP or placeholder text) into Colab Secrets / .env."
        ) from exc
    return cleaned


def _validate_single_line_secret(key: str, value: str) -> str:
    """Fail fast on accidental multiline pastes, stray internal spaces, or non-numeric MPIN."""
    if "\n" in value or "\r" in value:
        line_count = len([ln for ln in value.splitlines() if ln.strip()])
        raise ValueError(
            f"{key} contains multiple lines ({line_count} values detected). "
            f"Update {key} in Colab Secrets / .env to contain only ONE single value."
        )
    if key in ("ANGEL_API_KEY", "ANGEL_CLIENT_ID", "ANGEL_PIN") and re.search(r"\s", value):
        raise ValueError(
            f"{key} contains unexpected whitespace. Check Colab Secrets / .env for accidental spaces."
        )
    if key == "ANGEL_PIN" and not value.isdigit():
        raise ValueError("ANGEL_PIN must contain digits only (your Angel One MPIN).")
    return value


def load_angel_credentials(
    dotenv_path: str | Path | None = None,
    require_totp_secret: bool = True,
) -> AngelCredentials:
    """Securely load SmartAPI secrets from Colab userdata, environment variables, or `.env`.

    Lookup order per key:
      1. `google.colab.userdata` (when running in Colab)
      2. Process environment (`os.environ`)
      3. Local `.env` file (optional fallback)

    Secrets are never hardcoded, logged, or included in error messages.
    """
    required_keys: tuple[str, ...] = (
        ("ANGEL_API_KEY", "ANGEL_CLIENT_ID", "ANGEL_PIN", "ANGEL_TOTP_SECRET")
        if require_totp_secret
        else ("ANGEL_API_KEY", "ANGEL_CLIENT_ID", "ANGEL_PIN")
    )
    all_keys = ("ANGEL_API_KEY", "ANGEL_CLIENT_ID", "ANGEL_PIN", "ANGEL_TOTP_SECRET")

    colab_userdata = None
    if is_colab():
        try:
            from google.colab import userdata as colab_userdata  # type: ignore[import-not-found]
        except Exception:
            colab_userdata = None

    dotenv_values: dict[str, str] = {}
    candidate_env_files: list[Path] = []
    if dotenv_path is not None:
        candidate_env_files.append(Path(dotenv_path))
    else:
        candidate_env_files.append(Path.cwd() / ".env")
        if "__file__" in globals():
            candidate_env_files.append(Path(__file__).resolve().parents[1] / ".env")
    for env_file in candidate_env_files:
        if env_file.is_file():
            dotenv_values.update(_parse_dotenv_file(env_file))
            break

    resolved: dict[str, str] = {}
    missing: list[str] = []

    for key in all_keys:
        val: str | None = None

        if colab_userdata is not None:
            try:
                secret = colab_userdata.get(key)
                if secret is not None:
                    cleaned = _clean_secret_value(str(secret))
                    if cleaned:
                        val = cleaned
            except Exception:
                val = None

        if not val:
            env_val = os.environ.get(key)
            if env_val is not None:
                cleaned = _clean_secret_value(env_val)
                if cleaned:
                    val = cleaned

        if not val:
            file_val = dotenv_values.get(key)
            if file_val is not None:
                cleaned = _clean_secret_value(file_val)
                if cleaned:
                    val = cleaned

        if val:
            resolved[key] = _validate_single_line_secret(key, val)
        elif key in required_keys:
            missing.append(key)
        else:
            resolved[key] = ""

    if missing:
        raise RuntimeError(
            f"Missing Angel One credential(s): {', '.join(missing)}. "
            "Add them to Colab Secrets (`google.colab.userdata`), export them as "
            "environment variables, or place them in a local `.env` file."
        )

    return AngelCredentials(
        api_key=resolved["ANGEL_API_KEY"],
        client_id=resolved["ANGEL_CLIENT_ID"],
        pin=resolved["ANGEL_PIN"],
        totp_secret=resolved["ANGEL_TOTP_SECRET"],
    )


# =============================================================================
# SYMBOL / LOOKBACK HELPERS & VALIDATED CONFIG DATACLASS
# =============================================================================
def normalize_symbol(symbol: str, exchange: str) -> str:
    """Normalize user symbol for SmartAPI lookup (e.g., MCX CRUDEMINI -> CRUDEOILM)."""
    clean = symbol.strip().upper()
    exch = exchange.strip().upper()
    if exch == "MCX":
        return MCX_SYMBOL_ALIASES.get(clean, clean)
    if exch == "NSE" and "-" not in clean:
        return f"{clean}-EQ"
    return clean


def get_lookback_days(lookback: str) -> int:
    """Convert lookback token ('6m', '2y', or '<N>d'/'<N>m'/'<N>y') to integer days."""
    key = lookback.strip().lower()
    if key in LOOKBACK_DAYS_MAP:
        return LOOKBACK_DAYS_MAP[key]
    if len(key) >= 2 and key[:-1].isdigit():
        qty = int(key[:-1])
        unit = key[-1]
        if unit == "d":
            return qty
        if unit == "m":
            return qty * 30
        if unit == "y":
            return qty * 365
    raise ValueError(
        f"Unsupported LOOKBACK={lookback!r}. Expected '6m', '2y', or '<N>d'/'<N>m'/'<N>y'."
    )


def get_session_rule(exchange: str) -> ExchangeSessionRule:
    """Return session rules for the configured exchange."""
    exch = exchange.strip().upper()
    if exch not in EXCHANGE_SESSION_RULES:
        raise ValueError(
            f"Unsupported EXCHANGE={exchange!r}. Expected one of {sorted(EXCHANGE_SESSION_RULES)}."
        )
    return EXCHANGE_SESSION_RULES[exch]


@dataclass(frozen=True)
class PipelineConfig:
    """Immutable, validated runtime configuration built from top-level settings."""

    symbol: str = SYMBOL
    exchange: str = EXCHANGE
    lookback: str = LOOKBACK
    interval: str = INTERVAL
    chunk_days: int = CHUNK_DAYS
    target_mode: str = TARGET_MODE
    horizon_bars: int = HORIZON_BARS
    tp_atr_mult: float = TP_ATR_MULT
    sl_atr_mult: float = SL_ATR_MULT
    primary_strategy: str = PRIMARY_STRATEGY
    primary_cooldown_bars: int = PRIMARY_COOLDOWN_BARS
    enforce_htf_trend_filter: bool = ENFORCE_HTF_TREND_FILTER
    min_primary_adx: float = MIN_PRIMARY_ADX
    min_primary_atr_pct: float = MIN_PRIMARY_ATR_PCT
    apply_causal_mcx_roll_adjustment: bool = APPLY_CAUSAL_MCX_ROLL_ADJUSTMENT
    enforce_overlap_mask: bool = ENFORCE_OVERLAP_MASK
    enforce_eia_blackout: bool = ENFORCE_EIA_BLACKOUT
    enable_macro_parity_features: bool = ENABLE_MACRO_PARITY_FEATURES
    prune_corr_threshold: float = PRUNE_CORR_THRESHOLD
    pruned_feature_min: int = PRUNED_FEATURE_MIN
    pruned_feature_max: int = PRUNED_FEATURE_MAX
    sign_consistency_min_folds: int = SIGN_CONSISTENCY_MIN_FOLDS
    small_n_eff_threshold: float = SMALL_N_EFF_THRESHOLD
    use_sample_uniqueness: bool = USE_SAMPLE_UNIQUENESS
    recency_half_life_days: float | None = RECENCY_HALF_LIFE_DAYS
    enable_optuna: bool = ENABLE_OPTUNA
    n_optuna_trials: int = N_OPTUNA_TRIALS
    calibration_mode: str = CALIBRATION_MODE
    small_n_val_raw_calibration_threshold: int = SMALL_N_VAL_RAW_CALIBRATION_THRESHOLD
    threshold_mode: str = THRESHOLD_MODE
    wf_mode: str = WF_MODE
    wf_n_folds: int = WF_N_FOLDS
    wf_train_months: int = WF_TRAIN_MONTHS
    wf_val_months: int = WF_VAL_MONTHS
    wf_test_months: int = WF_TEST_MONTHS
    train_ratio: float = TRAIN_RATIO
    val_ratio: float = VAL_RATIO
    test_ratio: float = TEST_RATIO
    purge_bars: int = PURGE_BARS
    live_shadow_start_date: str = LIVE_SHADOW_START_DATE
    friction_bps_oneway_fut: float = FRICTION_BPS_ONEWAY_FUT
    friction_bps_oneway_opt_proxy: float = FRICTION_BPS_ONEWAY_OPT_PROXY
    round_trip_inr: float | None = ROUND_TRIP_INR
    target_friction_regime: str = TARGET_FRICTION_REGIME
    cost_bps: float = COST_BPS
    slippage_bps: float = SLIPPAGE_BPS
    max_trades_per_day: int = MAX_TRADES_PER_DAY
    enforce_option_dte_mask: bool = ENFORCE_OPTION_DTE_MASK
    min_option_dte_days: int = MIN_OPTION_DTE_DAYS
    account_capital_inr: float = ACCOUNT_CAPITAL_INR
    risk_per_trade_pct: float = RISK_PER_TRADE_PCT
    max_daily_loss_pct: float = MAX_DAILY_LOSS_PCT
    max_entry_slippage_bps: float = MAX_ENTRY_SLIPPAGE_BPS
    min_futures_roll_dte_days: int = MIN_FUTURES_ROLL_DTE_DAYS
    default_lot_size: int = DEFAULT_LOT_SIZE
    discontinuity_max_bar_jump: float = DISCONTINUITY_MAX_BAR_JUMP
    discontinuity_max_gap_jump: float = DISCONTINUITY_MAX_GAP_JUMP
    require_positive_val_edge: bool = REQUIRE_POSITIVE_VAL_EDGE
    seed: int = SEED
    device: Literal["cuda", "cpu"] = "cpu"
    artifacts_dir: Path = Path("./artifacts")

    def __post_init__(self) -> None:
        if self.exchange.upper() not in EXCHANGE_SESSION_RULES:
            raise ValueError(f"Unsupported exchange: {self.exchange!r}")
        if self.interval.upper() not in INTERVAL_MINUTES_MAP:
            raise ValueError(f"Unsupported interval: {self.interval!r}")
        max_chunk = INTERVAL_MAX_CHUNK_DAYS.get(self.interval.upper(), 90)
        if not (1 <= self.chunk_days <= max_chunk):
            raise ValueError(
                f"CHUNK_DAYS must be between 1 and {max_chunk} for SmartAPI {self.interval} limits, "
                f"got {self.chunk_days}."
            )
        if self.target_mode not in ("triple_barrier", "binary_return", "regression", "meta_ev"):
            raise ValueError(
                f"Unsupported TARGET_MODE={self.target_mode!r}. "
                "Use 'triple_barrier', 'binary_return', 'regression', or 'meta_ev'."
            )
        if self.primary_strategy not in VALID_PRIMARY_STRATEGIES:
            raise ValueError(
                f"Unsupported PRIMARY_STRATEGY={self.primary_strategy!r}. "
                f"Expected one of {VALID_PRIMARY_STRATEGIES}."
            )
        if isinstance(self.primary_cooldown_bars, bool) or int(self.primary_cooldown_bars) < 0:
            raise ValueError(
                f"PRIMARY_COOLDOWN_BARS must be a non-negative integer, got {self.primary_cooldown_bars!r}."
            )
        if self.threshold_mode not in VALID_THRESHOLD_MODES:
            raise ValueError(
                f"Unsupported THRESHOLD_MODE={self.threshold_mode!r}. "
                f"Expected one of {VALID_THRESHOLD_MODES}."
            )
        if self.wf_mode not in VALID_WF_MODES:
            raise ValueError(
                f"Unsupported WF_MODE={self.wf_mode!r}. "
                f"Expected one of {VALID_WF_MODES}."
            )
        if self.recency_half_life_days is not None:
            hl_val = float(self.recency_half_life_days)
            if not math.isfinite(hl_val) or hl_val < 0.0:
                raise ValueError(
                    f"RECENCY_HALF_LIFE_DAYS must be finite and >= 0 (or None), got {self.recency_half_life_days!r}."
                )
        if self.target_friction_regime not in ("fut", "opt_proxy"):
            raise ValueError(
                f"Unsupported TARGET_FRICTION_REGIME={self.target_friction_regime!r}. "
                "Use 'fut' or 'opt_proxy'."
            )
        if self.calibration_mode not in ("raw", "sigmoid", "auto"):
            raise ValueError(
                f"Unsupported CALIBRATION_MODE={self.calibration_mode!r}. "
                "Use 'raw', 'sigmoid', or 'auto'."
            )
        if self.round_trip_inr is not None and float(self.round_trip_inr) < 0.0:
            raise ValueError(f"ROUND_TRIP_INR must be >= 0, got {self.round_trip_inr}.")
        if self.tp_atr_mult <= 0.0 or self.sl_atr_mult <= 0.0:
            raise ValueError("TP_ATR_MULT and SL_ATR_MULT must be > 0.")
        if self.min_primary_adx < 0.0:
            raise ValueError("MIN_PRIMARY_ADX must be >= 0.")
        if not math.isfinite(float(self.min_primary_atr_pct)) or float(self.min_primary_atr_pct) < 0.0:
            raise ValueError("MIN_PRIMARY_ATR_PCT must be finite and >= 0.")
        if self.sign_consistency_min_folds < 1 or self.sign_consistency_min_folds > 5:
            raise ValueError("SIGN_CONSISTENCY_MIN_FOLDS must be between 1 and 5.")
        if self.small_n_eff_threshold <= 0.0:
            raise ValueError("SMALL_N_EFF_THRESHOLD must be > 0.")
        ratio_sum = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(ratio_sum - 1.0) > 1e-6:
            raise ValueError(
                f"TRAIN_RATIO + VAL_RATIO + TEST_RATIO must equal 1.0, got {ratio_sum:.6f}."
            )
        if self.horizon_bars < 1:
            raise ValueError("HORIZON_BARS must be >= 1.")
        if self.purge_bars < self.horizon_bars:
            raise ValueError(
                f"PURGE_BARS ({self.purge_bars}) must be >= HORIZON_BARS ({self.horizon_bars}) "
                "to prevent label overlap across splits."
            )
        if self.max_trades_per_day < 1:
            raise ValueError("MAX_TRADES_PER_DAY must be >= 1.")
        if self.pruned_feature_min < 1 or self.pruned_feature_max < self.pruned_feature_min:
            raise ValueError(
                f"Invalid pruned feature bounds: min={self.pruned_feature_min}, max={self.pruned_feature_max}."
            )
        if self.account_capital_inr <= 0.0 or not (0.0 < self.risk_per_trade_pct <= 25.0):
            raise ValueError("ACCOUNT_CAPITAL_INR must be > 0 and RISK_PER_TRADE_PCT in (0, 25].")
        if not (0.0 < self.max_daily_loss_pct <= 50.0) or self.max_entry_slippage_bps <= 0.0:
            raise ValueError("MAX_DAILY_LOSS_PCT must be in (0, 50] and MAX_ENTRY_SLIPPAGE_BPS > 0.")

    @property
    def run_optuna(self) -> bool:
        return self.enable_optuna

    @property
    def normalized_symbol(self) -> str:
        return normalize_symbol(self.symbol, self.exchange)

    @property
    def lookback_days(self) -> int:
        return get_lookback_days(self.lookback)

    @property
    def interval_minutes(self) -> int:
        return INTERVAL_MINUTES_MAP[self.interval.upper()]

    @property
    def session_rule(self) -> ExchangeSessionRule:
        return get_session_rule(self.exchange)

    @property
    def is_meta_tb(self) -> bool:
        """True only for optional `meta_ev` mode (direct Meta-Expectancy Regression on realized ATR trade return)."""
        return self.target_mode == "meta_ev"

    @property
    def uses_primary_side(self) -> bool:
        """True when primary rule sets direction (`triple_barrier`, `binary_return`, `meta_ev`, and `regression` meta-labeling)."""
        return self.target_mode in ("triple_barrier", "binary_return", "meta_ev", "regression")

    @property
    def is_classification(self) -> bool:
        """True for binary probability classification (`triple_barrier` strict TP-hit or `binary_return`)."""
        return self.target_mode in ("triple_barrier", "binary_return")

    @property
    def is_multiclass_tb(self) -> bool:
        """Deprecated alias (kept False for backwards compatibility)."""
        return False

    @property
    def total_one_way_bps(self) -> float:
        """Return active one-way friction bps (linear futures baseline)."""
        return self.friction_bps_oneway_fut

    @property
    def gate_one_way_bps(self) -> float:
        """Return one-way friction bps enforced by the mandatory NO_TRADE gate."""
        return (
            self.friction_bps_oneway_opt_proxy
            if self.target_friction_regime == "opt_proxy"
            else self.friction_bps_oneway_fut
        )


def get_config(
    artifacts_dir: str | Path | None = None,
    **overrides: object,
) -> PipelineConfig:
    """Build a validated `PipelineConfig` from module-level defaults and optional overrides."""
    params: dict[str, object] = {
        "symbol": SYMBOL,
        "exchange": EXCHANGE.strip().upper(),
        "lookback": LOOKBACK,
        "interval": INTERVAL.strip().upper(),
        "chunk_days": CHUNK_DAYS,
        "target_mode": TARGET_MODE,
        "horizon_bars": HORIZON_BARS,
        "tp_atr_mult": TP_ATR_MULT,
        "sl_atr_mult": SL_ATR_MULT,
        "primary_strategy": PRIMARY_STRATEGY,
        "primary_cooldown_bars": PRIMARY_COOLDOWN_BARS,
        "enforce_htf_trend_filter": ENFORCE_HTF_TREND_FILTER,
        "min_primary_adx": MIN_PRIMARY_ADX,
        "min_primary_atr_pct": MIN_PRIMARY_ATR_PCT,
        "apply_causal_mcx_roll_adjustment": APPLY_CAUSAL_MCX_ROLL_ADJUSTMENT,
        "enforce_overlap_mask": ENFORCE_OVERLAP_MASK,
        "enforce_eia_blackout": ENFORCE_EIA_BLACKOUT,
        "enable_macro_parity_features": ENABLE_MACRO_PARITY_FEATURES,
        "prune_corr_threshold": PRUNE_CORR_THRESHOLD,
        "pruned_feature_min": PRUNED_FEATURE_MIN,
        "pruned_feature_max": PRUNED_FEATURE_MAX,
        "sign_consistency_min_folds": SIGN_CONSISTENCY_MIN_FOLDS,
        "small_n_eff_threshold": SMALL_N_EFF_THRESHOLD,
        "use_sample_uniqueness": USE_SAMPLE_UNIQUENESS,
        "recency_half_life_days": RECENCY_HALF_LIFE_DAYS,
        "enable_optuna": ENABLE_OPTUNA,
        "n_optuna_trials": N_OPTUNA_TRIALS,
        "calibration_mode": CALIBRATION_MODE,
        "small_n_val_raw_calibration_threshold": SMALL_N_VAL_RAW_CALIBRATION_THRESHOLD,
        "threshold_mode": THRESHOLD_MODE,
        "wf_mode": WF_MODE,
        "wf_n_folds": WF_N_FOLDS,
        "wf_train_months": WF_TRAIN_MONTHS,
        "wf_val_months": WF_VAL_MONTHS,
        "wf_test_months": WF_TEST_MONTHS,
        "train_ratio": TRAIN_RATIO,
        "val_ratio": VAL_RATIO,
        "test_ratio": TEST_RATIO,
        "purge_bars": PURGE_BARS,
        "live_shadow_start_date": LIVE_SHADOW_START_DATE,
        "friction_bps_oneway_fut": FRICTION_BPS_ONEWAY_FUT,
        "friction_bps_oneway_opt_proxy": FRICTION_BPS_ONEWAY_OPT_PROXY,
        "round_trip_inr": ROUND_TRIP_INR,
        "target_friction_regime": TARGET_FRICTION_REGIME,
        "cost_bps": COST_BPS,
        "slippage_bps": SLIPPAGE_BPS,
        "max_trades_per_day": MAX_TRADES_PER_DAY,
        "enforce_option_dte_mask": ENFORCE_OPTION_DTE_MASK,
        "min_option_dte_days": MIN_OPTION_DTE_DAYS,
        "account_capital_inr": ACCOUNT_CAPITAL_INR,
        "risk_per_trade_pct": RISK_PER_TRADE_PCT,
        "max_daily_loss_pct": MAX_DAILY_LOSS_PCT,
        "max_entry_slippage_bps": MAX_ENTRY_SLIPPAGE_BPS,
        "min_futures_roll_dte_days": MIN_FUTURES_ROLL_DTE_DAYS,
        "default_lot_size": DEFAULT_LOT_SIZE,
        "discontinuity_max_bar_jump": DISCONTINUITY_MAX_BAR_JUMP,
        "discontinuity_max_gap_jump": DISCONTINUITY_MAX_GAP_JUMP,
        "require_positive_val_edge": REQUIRE_POSITIVE_VAL_EDGE,
        "seed": SEED,
        "device": detect_device(),
        "artifacts_dir": get_artifacts_dir(artifacts_dir),
    }
    if "run_optuna" in overrides:
        overrides = dict(overrides)
        overrides["enable_optuna"] = overrides.pop("run_optuna")
    params.update(overrides)
    if "artifacts_dir" in overrides and overrides["artifacts_dir"] is not None:
        params["artifacts_dir"] = Path(str(overrides["artifacts_dir"]))
    if "exchange" in overrides:
        params["exchange"] = str(overrides["exchange"]).strip().upper()
    if "interval" in overrides:
        params["interval"] = str(overrides["interval"]).strip().upper()
    if "calibration_mode" in overrides and overrides["calibration_mode"] is not None:
        params["calibration_mode"] = str(overrides["calibration_mode"]).strip().lower()
    if "primary_strategy" in overrides and overrides["primary_strategy"] is not None:
        params["primary_strategy"] = str(overrides["primary_strategy"]).strip().lower()
    if "primary_cooldown_bars" in overrides and overrides["primary_cooldown_bars"] is not None:
        raw_cd = overrides["primary_cooldown_bars"]
        if isinstance(raw_cd, bool):
            raise ValueError(f"PRIMARY_COOLDOWN_BARS must be a non-negative integer, got {raw_cd!r}.")
        params["primary_cooldown_bars"] = int(raw_cd)  # type: ignore[arg-type]
    if "threshold_mode" in overrides and overrides["threshold_mode"] is not None:
        params["threshold_mode"] = str(overrides["threshold_mode"]).strip().lower()
    if "wf_mode" in overrides and overrides["wf_mode"] is not None:
        params["wf_mode"] = str(overrides["wf_mode"]).strip().lower()
    if params.get("recency_half_life_days") is not None:
        hl_f = float(params["recency_half_life_days"])  # type: ignore[arg-type]
        if math.isfinite(hl_f) and hl_f == 0.0:
            params["recency_half_life_days"] = None
        else:
            params["recency_half_life_days"] = hl_f
    # Clamp chunk_days automatically if user overrides interval to a shorter timeframe
    max_c = INTERVAL_MAX_CHUNK_DAYS.get(str(params["interval"]), 90)
    if "chunk_days" not in overrides and int(params["chunk_days"]) > max_c:  # type: ignore[arg-type]
        params["chunk_days"] = max_c
    # Ensure purge_bars stays >= 3x horizon_bars when user overrides horizon_bars without explicit purge_bars
    if "horizon_bars" in overrides and "purge_bars" not in overrides:
        params["purge_bars"] = max(int(params["purge_bars"]), 3 * int(params["horizon_bars"]))  # type: ignore[arg-type]
    return PipelineConfig(**params)  # type: ignore[arg-type]


DEVICE: Literal["cuda", "cpu"] = detect_device()
