import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
import yaml
from dotenv import load_dotenv

# Load local .env secrets
load_dotenv()


class AppConfig:
    """
    Central configuration loader. Loads environment variables (secrets) 
    and YAML settings, providing type-safe properties for our scripts.
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        self.config_path = Path(config_path)
        self._yaml_data = self._load_yaml()

        # Load API keys from environment
        self.alpaca_api_key = os.getenv("ALPACA_API_KEY")
        self.alpaca_secret_key = os.getenv("ALPACA_SECRET_KEY")

        if not self.alpaca_api_key or not self.alpaca_secret_key:
            raise ValueError(
                "Missing Alpaca API credentials. Please set ALPACA_API_KEY and ALPACA_SECRET_KEY in your .env file."
            )

    def _load_yaml(self) -> Dict[str, Any]:
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found at {self.config_path}")
        with open(self.config_path, "r") as f:
            return yaml.safe_load(f)

    @property
    def raw_dir(self) -> str:
        return self._yaml_data["data"]["raw_dir"]

    @property
    def processed_dir(self) -> str:
        return self._yaml_data["data"]["processed_dir"]

    @property
    def symbols(self) -> List[str]:
        return self._yaml_data["data"]["symbols"]

    @property
    def timeframes(self) -> List[str]:
        return self._yaml_data["data"]["timeframes"]

    @property
    def default_start_date(self) -> datetime:
        date_str = self._yaml_data["data"]["default_start_date"]
        # Parse ISO string safely and force UTC timezone awareness
        dt = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc)

    @property
    def validation_config(self) -> Dict[str, Any]:
        return self._yaml_data.get("validation", {})
