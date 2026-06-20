import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional
import pandas as pd

logger = logging.getLogger(__name__)


class ManualIngestionManager:
    """
    Handles the parsing, standardization, and merging of manually provided 
    historical data files (CSV, Parquet, Excel) into the local raw database.
    """

    def __init__(self, base_data_dir: str = "data/raw"):
        """
        Parameters:
        -----------
        base_data_dir : str
            The base folder path where processed raw files are stored.
        """
        self.base_dir = Path(base_data_dir)

    def _get_file_path(self, symbol: str, timeframe: str) -> Path:
        """Generates the standardized local storage file path."""
        safe_symbol = symbol.replace("/", "_").replace(":", "_")
        return self.base_dir / timeframe / f"{safe_symbol}.parquet"

    def _load_file(self, file_path: Path) -> pd.DataFrame:
        """
        Dynamically reads a file based on its file extension.
        """
        ext = file_path.suffix.lower()
        try:
            if ext == ".csv":
                return pd.read_csv(file_path)
            elif ext in [".xlsx", ".xls"]:
                return pd.read_excel(file_path)
            elif ext in [".parquet", ".pq"]:
                return pd.read_parquet(file_path)
            else:
                raise ValueError(f"Unsupported file format: {ext}")
        except Exception as e:
            logger.error(f"Failed to read manual file at {file_path}: {str(e)}")
            raise

    def _normalize_timestamps(self, series: pd.Series) -> pd.Series:
        """
        Normalizes variable timestamp formats (Unix epoch in s/ms, or ISO strings) 
        into timezone-aware UTC Datetime structures.
        """
        # If already datetime-like, return immediately
        if pd.api.types.is_datetime64_any_dtype(series):
            return pd.to_datetime(series, utc=True)

        # Check if the series is numeric (Unix epoch representation)
        if pd.api.types.is_numeric_dtype(series):
            # Differentiate between seconds and milliseconds
            # Milliseconds will typically have values > 1e11 (post year 1973)
            if series.max() > 1e11:
                return pd.to_datetime(series, unit="ms", utc=True)
            else:
                return pd.to_datetime(series, unit="s", utc=True)

        # Fallback to general parsing for string timestamps
        return pd.to_datetime(series, utc=True)

    def _normalize_schema(
        self, df: pd.DataFrame, col_map: Dict[str, str], symbol: str
    ) -> pd.DataFrame:
        """
        Standardizes column headers, indices, and data types.
        """
        df = df.copy()

        # Check that all keys in user map exist in the dataframe
        missing_source_cols = [col for col in col_map.keys() if col not in df.columns]
        if missing_source_cols:
            raise KeyError(
                f"Configured source columns {missing_source_cols} not found in input file."
            )

        # Rename columns to standardized naming schema
        df = df.rename(columns=col_map)

        # Ensure all standardized columns exist after mapping
        required_cols = ["timestamp", "open", "high", "low", "close", "volume"]
        missing_target_cols = [col for col in required_cols if col not in df.columns]
        if missing_target_cols:
            raise ValueError(
                f"Mapping failed to resolve all required target columns. Missing: {missing_target_cols}"
            )

        # Clean and parse timestamps
        df["timestamp"] = self._normalize_timestamps(df["timestamp"])

        # Force correct types on numeric columns
        numeric_cols = ["open", "high", "low", "close", "volume"]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

        # Assign asset metadata and structure MultiIndex
        df["symbol"] = symbol
        df = df.set_index(["symbol", "timestamp"])

        # Clean up and order target columns
        return df[numeric_cols]

    def ingest_file(
        self, file_path: str, symbol: str, timeframe: str, col_map: Dict[str, str]
    ) -> bool:
        """
        Orchestrates loading, cleaning, and merging a manual data drop.

        Parameters:
        -----------
        file_path : str
            Path to the manual file.
        symbol : str
            Symbol name (e.g. 'BTC/USD').
        timeframe : str
            Target timeframe subdirectory (e.g. '1h').
        col_map : Dict[str, str]
            Column mapping dict translating external columns to internal schema:
            e.g., {'Date': 'timestamp', 'Close': 'close', ...}

        Returns:
        --------
        bool
            True if ingestion succeeded, False otherwise.
        """
        p_file = Path(file_path)
        if not p_file.exists():
            logger.error(f"Manual file not found at {file_path}")
            return False

        try:
            # 1. Load file
            logger.info(f"Loading manual file: {p_file}")
            raw_df = self._load_file(p_file)

            # 2. Convert and validate schema to match system standards
            logger.info("Normalizing schema of manual file...")
            normalized_df = self._normalize_schema(raw_df, col_map, symbol)

            # 3. Resolve merge conflicts with local raw storage
            dest_path = self._get_file_path(symbol, timeframe)
            dest_path.parent.mkdir(parents=True, exist_ok=True)

            if dest_path.exists():
                logger.info(f"Existing file found at {dest_path}. Merging data...")
                existing_df = pd.read_parquet(dest_path)
                
                # Combine both datasets, keeping manual update values as source of truth if overlaps happen
                combined_df = pd.concat([existing_df, normalized_df])
                combined_df = combined_df[
                    ~combined_df.index.duplicated(keep="last")
                ].sort_index()
            else:
                logger.info(f"Creating new raw database store at {dest_path}")
                combined_df = normalized_df.sort_index()

            # 4. Save to local raw storage
            combined_df.to_parquet(dest_path, engine="pyarrow", compression="snappy")
            logger.info(
                f"Successfully integrated {len(normalized_df)} rows from {p_file} to {dest_path}"
            )
            return True

        except Exception as e:
            logger.error(f"Failed to manually ingest file {file_path}: {str(e)}")
            return False
