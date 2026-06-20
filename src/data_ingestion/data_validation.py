import logging
from dataclasses import dataclass, field
from datetime import timedelta, timezone
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DataValidationError(Exception):
    """Raised when data structure is fundamentally broken and cannot be processed."""

    pass


@dataclass
class ValidationReport:
    """Container storing metadata of the validation execution run."""

    symbol: str
    timeframe: str
    initial_rows: int
    final_rows: int = 0
    gaps_filled: int = 0
    outliers_detected: int = 0
    stale_sequences_detected: int = 0
    value_sanity_corrections: int = 0
    warnings: List[str] = field(default_factory=list)
    is_valid: bool = True


class DataValidator:
    """
    Validates and cleans raw financial data.
    Ensures mathematical consistency, temporal continuity, and flags/cleans statistical anomalies.
    """

    def __init__(self, config: Optional[Dict] = None):
        """
        Parameters:
        -----------
        config : Optional[Dict]
            Custom parameters for thresholds. If None, default robust parameters are used.
        """
        self.config = config or {}
        self.max_stale_bars = self.config.get("max_stale_bars", 24)  # hourly bars equivalent to 1 day
        self.z_score_threshold = self.config.get("z_score_threshold", 6.0)  # standard deviation limit
        self.volatility_window = self.config.get("volatility_window", 20)  # periods for rolling metrics

    def validate_schema(self, df: pd.DataFrame) -> None:
        """
        Validates index structure and presence of core columns.
        Raises DataValidationError if checks fail.
        """
        if df is None or df.empty:
            raise DataValidationError("DataFrame is empty or None.")

        # Check for expected MultiIndex levels
        expected_index_levels = ["symbol", "timestamp"]
        if not all(level in df.index.names for level in expected_index_levels):
            raise DataValidationError(
                f"DataFrame index must contain levels: {expected_index_levels}. Current: {df.index.names}"
            )

        # Check for core columns
        required_cols = ["open", "high", "low", "close", "volume"]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise DataValidationError(
                f"DataFrame is missing required columns: {missing_cols}"
            )

    def check_value_sanity(
        self, df: pd.DataFrame, report: ValidationReport
    ) -> pd.DataFrame:
        """
        Enforces physical bounds on prices and volumes.
        Corrects high/low discrepancies and logs adjustments to the report.
        """
        df = df.copy()

        # 1. Non-positive price checks
        for col in ["open", "high", "low", "close"]:
            invalid_mask = df[col] <= 0
            if invalid_mask.any():
                count = invalid_mask.sum()
                report.warnings.append(
                    f"Found {count} non-positive values in column '{col}'. Replacing with NaN for forward filling."
                )
                df.loc[invalid_mask, col] = np.nan
                report.value_sanity_corrections += count

        # 2. Negative volume checks
        if (df["volume"] < 0).any():
            count = (df["volume"] < 0).sum()
            report.warnings.append(
                f"Found {count} negative volume entries. Forcing to zero."
            )
            df.loc[df["volume"] < 0, "volume"] = 0.0
            report.value_sanity_corrections += count

        # 3. Structural bounds: High must be maximum, Low must be minimum
        # Adjust High
        high_violations = df["high"] < df[["open", "close"]].max(axis=1)
        if high_violations.any():
            count = high_violations.sum()
            df.loc[high_violations, "high"] = df[["open", "close", "high"]].max(axis=1)
            report.warnings.append(
                f"Corrected {count} instances where 'high' was lower than 'open' or 'close'."
            )
            report.value_sanity_corrections += count

        # Adjust Low
        low_violations = df["low"] > df[["open", "close"]].min(axis=1)
        if low_violations.any():
            count = low_violations.sum()
            df.loc[low_violations, "low"] = df[["open", "close", "low"]].min(axis=1)
            report.warnings.append(
                f"Corrected {count} instances where 'low' was higher than 'open' or 'close'."
            )
            report.value_sanity_corrections += count

        return df

    def detect_and_handle_gaps(
        self, df: pd.DataFrame, timeframe: str, report: ValidationReport
    ) -> pd.DataFrame:
        """
        Re-indexes the DataFrame on a continuous time-grid to find missing periods.
        Forward-fills prices and zero-fills volume to avoid lookahead bias.
        """
        # We group by the MultiIndex level 'symbol' to handle each asset independently
        symbol = df.index.get_level_values("symbol").unique()[0]
        df_asset = df.xs(symbol, level="symbol")

        # Define pandas offset frequency
        freq_map = {"1m": "1T", "5m": "5T", "15m": "15T", "1h": "1H", "1d": "1D"}
        pandas_freq = freq_map.get(timeframe)

        if not pandas_freq:
            report.warnings.append(
                f"Timeframe '{timeframe}' has no frequency map. Skipping gap detection."
            )
            return df

        # Generate standard timeline range
        min_time = df_asset.index.min()
        max_time = df_asset.index.max()
        full_time_grid = pd.date_range(
            start=min_time, end=max_time, freq=pandas_freq, tz=min_time.tzinfo
        )

        if len(full_time_grid) > len(df_asset):
            gaps = len(full_time_grid) - len(df_asset)
            report.gaps_filled = gaps
            report.warnings.append(
                f"Detected {gaps} missing bars. Re-indexing and interpolating."
            )

            # Re-index to full continuous time grid
            df_reindexed = df_asset.reindex(full_time_grid)
            df_reindexed.index.name = "timestamp"

            # Forward fill price columns so we do not project future info (lookahead bias)
            price_cols = ["open", "high", "low", "close"]
            df_reindexed[price_cols] = df_reindexed[price_cols].ffill()

            # Volumes during gaps must be zero as no trades took place
            df_reindexed["volume"] = df_reindexed["volume"].fillna(0.0)

            # Reconstruct MultiIndex
            df_reindexed["symbol"] = symbol
            df_reindexed = df_reindexed.set_index("symbol", append=True).swaplevel(
                "symbol", "timestamp"
            )
            return df_reindexed

        return df

    def detect_outliers(
        self, df: pd.DataFrame, report: ValidationReport
    ) -> pd.DataFrame:
        """
        Detects anomalies (e.g. flash crashes/API errors) using rolling Z-scores of returns.
        """
        df = df.copy()
        close_prices = df["close"]

        # Calculate log returns
        log_returns = np.log(close_prices / close_prices.shift(1)).fillna(0)

        # Compute rolling stats (mean and std dev)
        rolling_mean = log_returns.rolling(window=self.volatility_window).mean()
        rolling_std = log_returns.rolling(window=self.volatility_window).std().replace(0, 1e-8)

        z_scores = (log_returns - rolling_mean) / rolling_std

        # Identify values exceeding the threshold
        outlier_mask = np.abs(z_scores) > self.z_score_threshold

        if outlier_mask.any():
            count = outlier_mask.sum()
            report.outliers_detected = count
            report.warnings.append(
                f"Detected {count} return outliers exceeding Z-Score: {self.z_score_threshold}."
            )
            # Standard treatment: replace outlier with previous close (freeze price return to 0)
            # This ensures strategies don't enter/exit on bad pricing spikes
            df.loc[outlier_mask, "close"] = df["close"].shift(1)
            df.loc[outlier_mask, "high"] = df["close"]
            df.loc[outlier_mask, "low"] = df["close"]
            df.loc[outlier_mask, "open"] = df["close"]

        return df

    def detect_stale_data(
        self, df: pd.DataFrame, report: ValidationReport
    ) -> None:
        """
        Identifies flatlining patterns where prices remain frozen.
        """
        close_prices = df["close"]
        # Find consecutive duplicate counts
        is_duplicate = close_prices.diff() == 0
        consecutive_duplicates = is_duplicate.groupby(
            (~is_duplicate).cumsum()
        ).cumsum()

        stale_runs = consecutive_duplicates >= self.max_stale_bars
        if stale_runs.any():
            count = stale_runs.sum()
            report.stale_sequences_detected = count
            report.warnings.append(
                f"Detected {count} instances of stale (flatline) pricing for >= {self.max_stale_bars} periods."
            )

    def clean_and_validate(
        self, df: pd.DataFrame, timeframe: str
    ) -> Tuple[pd.DataFrame, List[ValidationReport]]:
        """
        Main runner function that validates and cleans a MultiIndex DataFrame.
        Groups data by asset symbol before execution to prevent cross-contamination.
        """
        self.validate_schema(df)

        cleaned_dfs = []
        reports = []

        # Group data by symbol to process independently
        for symbol, group in df.groupby(level="symbol", group_keys=False):
            report = ValidationReport(
                symbol=str(symbol),
                timeframe=timeframe,
                initial_rows=len(group),
            )

            try:
                # 1. Physical limits validation
                temp_df = self.check_value_sanity(group, report)

                # 2. Time-series continuity validation
                temp_df = self.detect_and_handle_gaps(temp_df, timeframe, report)

                # 3. Statistical anomalies validation
                temp_df = self.detect_outliers(temp_df, report)

                # 4. Inactive market auditing
                self.detect_stale_data(temp_df, report)

                # Update report
                report.final_rows = len(temp_df)
                cleaned_dfs.append(temp_df)

            except Exception as e:
                report.is_valid = False
                report.warnings.append(f"Validation execution aborted. Error: {str(e)}")
                cleaned_dfs.append(group)
                logger.error(f"Failed to validate {symbol}: {str(e)}")

            reports.append(report)

        # Recombine groups into a single MultiIndex DataFrame
        final_df = pd.concat(cleaned_dfs).sort_index()
        return final_df, reports
