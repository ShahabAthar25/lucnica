from abc import ABC, abstractmethod
from datetime import datetime
from typing import List, Optional
import pandas as pd


class BaseDataClient(ABC):
    """
    Abstract Base Class acting as an interface for all data providers.
    Any new data provider (e.g., CCXT, Binance, etc.) must implement this interface.
    """

    @abstractmethod
    def connect(self) -> None:
        """
        Establishes connection or initializes the internal API client.
        Raises an exception if connection or credentials verification fails.
        """
        pass

    @abstractmethod
    def fetch_historical_bars(
        self,
        symbols: List[str],
        timeframe: str,
        start: datetime,
        end: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """
        Fetches historical OHLCV data for a list of symbols.

        Parameters:
        -----------
        symbols : List[str]
            List of tickers to fetch (e.g., ['BTC/USD', 'ETH/USD'])
        timeframe : str
            Granularity of the data (e.g., '1m', '5m', '1h', '1d')
        start : datetime
            Query start time (should be timezone-aware UTC)
        end : Optional[datetime]
            Query end time. Defaults to current time if None.

        Returns:
        --------
        pd.DataFrame
            A standardized MultiIndex DataFrame with levels [symbol, timestamp]
            and columns: ['open', 'high', 'low', 'close', 'volume']
        """
        pass
