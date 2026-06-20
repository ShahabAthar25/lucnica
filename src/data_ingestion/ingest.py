import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional
import pandas as pd

from src.data_ingestion.interfaces import BaseDataClient

logger = logging.getLogger(__name__)


class DataIngestionManager:
    """
    Orchestrates the historical data ingestion process.
    Handles incremental updates, merges raw updates with historical cache,
    and manages storage files (Parquet format) locally.
    """

    def __init__(self, data_client: BaseDataClient, base_data_dir: str = "data/raw"):
        """
        Parameters:
        -----------
        data_client : BaseDataClient
            Any database client implementing the BaseDataClient interface (dependency injection).
        base_data_dir : str
            The base folder path where raw files will be stored.
        """
        self.client = data_client
        self.base_dir = Path(base_data_dir)
        self.client.connect()

    def _get_file_path(self, symbol: str, timeframe: str) -> Path:
        """
        Generates a safe local file path.
        Replaces characters like '/' to prevent directory path errors on disk.
        """
        safe_symbol = symbol.replace("/", "_").replace(":", "_")
        return self.base_dir / timeframe / f"{safe_symbol}.parquet"

    def _get_last_timestamp(self, file_path: Path) -> Optional[datetime]:
        """
        Reads the local Parquet file index to find the latest timestamp.
        Returns None if file is missing, empty, or corrupt.
        """
        if not file_path.exists():
            return None

        try:
            # We only read the schema/index metadata if possible,
            # but reading just the index or the tail is highly efficient in Parquet.
            # To preserve memory on large datasets, we read with pandas engine='pyarrow'.
            existing_df = pd.read_parquet(file_path, columns=[])
            if existing_df.empty:
                return None

            # Drop multi-index levels to grab the timestamp index easily
            timestamps = existing_df.index.get_level_values("timestamp")
            last_ts = timestamps.max()

            # Ensure timezone safety (all database datetimes must be UTC timezone-aware)
            if last_ts.tzinfo is None:
                last_ts = last_ts.tz_localize(timezone.utc)
            else:
                last_ts = last_ts.astimezone(timezone.utc)

            return last_ts

        except Exception as e:
            logger.warning(
                f"Failed to read existing metadata at {file_path}. Redownloading. Error: {str(e)}"
            )
            return None

    def ingest_symbol(
        self, symbol: str, timeframe: str, default_start: datetime
    ) -> bool:
        """
        Executes a localized update or full backfill for a single symbol.

        Returns:
        --------
        bool
            True if ingestion was successful, False otherwise.
        """
        file_path = self._get_file_path(symbol, timeframe)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        # 1. Determine local high-water mark (last collected timestamp)
        last_ts = self._get_last_timestamp(file_path)

        if last_ts:
            # Start query slightly after the last recorded timestamp to avoid duplicate overlaps
            start_query = last_ts
            logger.info(
                f"Incremental mode for {symbol} ({timeframe}). Existing high watermark: {last_ts}"
            )
        else:
            start_query = default_start
            logger.info(
                f"Fresh download mode for {symbol} ({timeframe}). Target start: {default_start}"
            )

        # Set execution ceiling
        end_query = datetime.now(timezone.utc)

        # 2. Prevent redundant small requests (e.g. if requested timeframe scale hasn't closed yet)
        if (end_query - start_query).total_seconds() < 60:
            logger.info(
                f"Data for {symbol} is up to date. Skipping remote query execution."
            )
            return True

        # 3. Pull new bars from provider
        try:
            new_df = self.client.fetch_historical_bars(
                symbols=[symbol],
                timeframe=timeframe,
                start=start_query,
                end=end_query,
            )

            if new_df.empty:
                logger.info(f"No new historical data returned for {symbol}.")
                return True

            # 4. Integrate new data with historical database
            if file_path.exists():
                old_df = pd.read_parquet(file_path)
                # Concatenate along index, prioritize new data if overlaps happen
                combined_df = pd.concat([old_df, new_df])
                # Deduplicate based on index levels [symbol, timestamp]
                # 'last' is critical to overwrite open/unclosed candles from prior runs
                combined_df = combined_df[
                    ~combined_df.index.duplicated(keep="last")
                ].sort_index()
            else:
                combined_df = new_df.sort_index()

            # Save dataset back to Parquet
            combined_df.to_parquet(file_path, engine="pyarrow", compression="snappy")
            logger.info(
                f"Successfully saved {len(combined_df)} total bars for {symbol} ({timeframe}) to {file_path}"
            )
            return True

        except Exception as e:
            logger.error(
                f"Critical error during ingestion routine for {symbol}: {str(e)}"
            )
            return False

    def ingest_symbols(
        self, symbols: List[str], timeframe: str, default_start: datetime
    ) -> Dict[str, bool]:
        """
        Helper method to batch ingest a collection of symbols sequentially.
        """
        results = {}
        for symbol in symbols:
            success = self.ingest_symbol(symbol, timeframe, default_start)
            results[symbol] = success
        return results
