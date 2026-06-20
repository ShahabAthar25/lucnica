import logging
from pathlib import Path
import pandas as pd

from src.config_loader import AppConfig
from src.data_ingestion.alpaca_client import AlpacaCryptoClient
from src.data_ingestion.data_validation import DataValidator
from src.data_ingestion.ingest import DataIngestionManager

# Setup basic logging to console
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger("pipeline_runner")


def run_pipeline() -> None:
    logger.info("Initializing system configuration...")
    config = AppConfig()

    # 1. Initialize our modular data API client (Alpaca)
    logger.info("Initializing Alpaca client connection...")
    alpaca_client = AlpacaCryptoClient(
        api_key=config.alpaca_api_key, secret_key=config.alpaca_secret_key
    )

    # 2. Inject client into the Data Ingestion Manager
    logger.info("Starting historical raw data synchronization...")
    ingestion_manager = DataIngestionManager(
        data_client=alpaca_client, base_data_dir=config.raw_dir
    )

    # Sync raw files sequentially
    for timeframe in config.timeframes:
        for symbol in config.symbols:
            logger.info(f"Syncing raw data for {symbol} ({timeframe})...")
            success = ingestion_manager.ingest_symbol(
                symbol=symbol,
                timeframe=timeframe,
                default_start=config.default_start_date,
            )
            if not success:
                logger.error(f"Failed to ingest raw data for {symbol} ({timeframe})")

    # 3. Process raw data through our Validation & Cleaning gatekeeper
    logger.info("Processing and validating datasets...")
    validator = DataValidator(config=config.validation_config)

    for timeframe in config.timeframes:
        for symbol in config.symbols:
            safe_symbol_name = symbol.replace("/", "_").replace(":", "_")
            raw_file_path = (
                Path(config.raw_dir) / timeframe / f"{safe_symbol_name}.parquet"
            )
            processed_file_path = (
                Path(config.processed_dir) / timeframe / f"{safe_symbol_name}.parquet"
            )

            if not raw_file_path.exists():
                logger.warning(
                    f"No raw data found at {raw_file_path}. Skipping validation step."
                )
                continue

            try:
                # Load the raw file
                raw_df = pd.read_parquet(raw_file_path)

                # Process through the validation layer
                logger.info(f"Running validation checks for {symbol} ({timeframe})...")
                validated_df, reports = validator.clean_and_validate(
                    raw_df, timeframe=timeframe
                )

                # Log the validation results
                for report in reports:
                    logger.info(
                        f"Validation completed for {report.symbol}."
                        f" Initial rows: {report.initial_rows} -> Final rows: {report.final_rows}."
                        f" Gaps filled: {report.gaps_filled}. Outliers fixed: {report.outliers_detected}."
                    )
                    if report.warnings:
                        logger.debug(f"Validation warnings: {report.warnings}")

                # Save the sanitized high-quality output
                processed_file_path.parent.mkdir(parents=True, exist_ok=True)
                validated_df.to_parquet(
                    processed_file_path, engine="pyarrow", compression="snappy"
                )
                logger.info(
                    f"Saved gold-standard processed data for {symbol} to {processed_file_path}"
                )

            except Exception as e:
                logger.critical(
                    f"Critical failure processing validation on {symbol}: {str(e)}"
                )


if __name__ == "__main__":
    run_pipeline()
