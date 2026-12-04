"""Data ingestion, synthetic dataset generation, and validation package."""

from src.data.loader import load_customer_csv, validate_required_columns

__all__ = ["load_customer_csv", "validate_required_columns"]
