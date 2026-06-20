import logging
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd
from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame as AlpacaTimeFrame

from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.data_ingestion.interfaces import BaseDataClient

logger = logging.getLogger(__name__)


class AlpacaCryptoClient(BaseDataClient):
    """
    Alpaca-specific implementation of the BaseDataClient.
    Handles data retrieval for cryptocurrency pairs using the Alpaca Markets SDK.
    """

    # Map our standardized string timeframes to Alpaca's internal TimeFrame enum
    TIMEFRAME_MAP: Dict[str, AlpacaTimeFrame] = {
        "1m": AlpacaTimeFrame.Minute,
        "5m": AlpacaTimeFrame(5, AlpacaTimeFrame.Minute),
        "15m": AlpacaTimeFrame(15, AlpacaTimeFrame.Minute),
        "1h": AlpacaTimeFrame.Hour,
        "1d": AlpacaTimeFrame.Day,
    }

    def __init__(self, api_key: str, secret_key: str):
        self._api_key = api_key
        self._secret_key = secret_key
        self._client: Optional[CryptoHistoricalDataClient] = None

    def connect(self) -> None:
        """
        Initializes the Alpaca SDK client.
        """
        try:
            # Note: CryptoHistoricalDataClient does not strictly require auth to construct
            # but using credentials avoids rate limits on public endpoints.
            self._client = CryptoHistoricalDataClient(
                api_key=self._api_key, secret_key=self._secret_key
            )
            logger.info("Successfully initialized Alpaca Crypto Historical Client.")
        except Exception as e:
            logger.error(f"Failed to initialize Alpaca Client: {str(e)}")
            raise ConnectionError(f"Alpaca Client Initialization Failed: {e}")

    def _map_timeframe(self, timeframe: str) -> AlpacaTimeFrame:
        """Converts standardized timeframe strings to Alpaca objects."""
        if timeframe not in self.TIMEFRAME_MAP:
            raise ValueError(
                f"Unsupported timeframe '{timeframe}'. Supported: {list(self.TIMEFRAME_MAP.keys())}"
            )
        return self.TIMEFRAME_MAP[timeframe]

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((ConnectionError, RuntimeError)),
        reraise=True,
    )
    def fetch_historical_bars(
        self,
        symbols: List[str],
        timeframe: str,
        start: datetime,
        end: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """
        Fetches historical bars from Alpaca with exponential backoff on failure.
        """
        if not self._client:
            raise RuntimeError(
                "Client is not connected. Call .connect() before fetching data."
            )

        alpaca_tf = self._map_timeframe(timeframe)
        end_time = end if end else datetime.utcnow()

        # Alpaca crypto API uses symbols like 'BTC/USD', 'ETH/USD'
        request_params = CryptoBarsRequest(
            symbol_or_symbols=symbols,
            timeframe=alpaca_tf,
            start=start,
            end=end_time,
        )

        try:
            logger.info(
                f"Querying Alpaca for {symbols} ({timeframe}) from {start} to {end_time}"
            )
            # The SDK fetches data and returns a structured object
            bars = self._client.get_crypto_bars(request_params)
            df = bars.df

            if df is None or df.empty:
                logger.warning("No data returned from Alpaca for specified query.")
                return pd.DataFrame()

            # Standardize output format
            standard_df = self._standardize_dataframe(df)
            return standard_df

        except Exception as e:
            logger.error(f"Error fetching historical bars from Alpaca: {str(e)}")
            raise

    def _standardize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Standardizes the output format of the DataFrame to match our system expectations:
        MultiIndex: [symbol, timestamp]
        Columns: ['open', 'high', 'low', 'close', 'volume']
        """
        # Alpaca multi-index is usually (symbol, timestamp)
        # We rename raw columns to lower case to match typical quantitative schemas
        df = df.copy()

        # Ensure index is named correctly
        df.index.names = ["symbol", "timestamp"]

        # Rename columns to standardized lowercase names
        rename_map = {
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "volume": "volume",
            "vwap": "vwap",
            "trade_count": "trade_count",
        }
        df = df.rename(columns=rename_map)

        # Select only our standardized core columns
        core_cols = ["open", "high", "low", "close", "volume"]
        # Keep extra fields if returned, but preserve core columns as priority
        all_cols = [col for col in core_cols if col in df.columns]

        return df[all_cols]
