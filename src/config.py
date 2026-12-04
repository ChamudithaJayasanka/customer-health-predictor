"""Central configuration for paths, schemas, and application settings.

All filesystem paths are derived relative to ``PROJECT_ROOT`` using ``pathlib``
so the project runs identically across operating systems and working directories.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Resolve project root dynamically (customer-health-predictor/)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class PathsConfig:
    """Relative project directory and key file paths."""

    root: Path = PROJECT_ROOT
    config_dir: Path = PROJECT_ROOT / "config"
    settings_file: Path = PROJECT_ROOT / "config" / "settings.yaml"

    data_dir: Path = PROJECT_ROOT / "data"
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_data_dir: Path = PROJECT_ROOT / "data" / "processed"
    sample_data_dir: Path = PROJECT_ROOT / "data" / "sample"
    synthetic_dataset_file: Path = PROJECT_ROOT / "data" / "raw" / "synthetic_customers.csv"

    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    notebooks_dir: Path = PROJECT_ROOT / "notebooks"
    reports_dir: Path = PROJECT_ROOT / "reports"
    reports_figures_dir: Path = PROJECT_ROOT / "reports" / "figures"
    logs_dir: Path = PROJECT_ROOT / "reports" / "logs"
    log_file: Path = PROJECT_ROOT / "reports" / "logs" / "app.log"


@dataclass(frozen=True)
class HealthThresholds:
    """Thresholds for mapping health scores (0-100) to customer risk tiers."""

    healthy_min: float = 70.0
    at_risk_min: float = 40.0

    # Canonical risk tier labels
    label_healthy: str = "Healthy"
    label_at_risk: str = "At Risk"
    label_critical: str = "Critical"


@dataclass(frozen=True)
class SchemaConfig:
    """Expected dataset column definitions."""

    id_column: str = "customer_id"
    target_column: str = "churn"
    categorical_features: tuple[str, ...] = ("plan_type",)
    numeric_features: tuple[str, ...] = (
        "tenure_months",
        "monthly_logins",
        "active_days",
        "feature_adoption",
        "avg_session_minutes",
        "support_tickets_30d",
        "payment_failures_90d",
        "days_since_last_login",
        "monthly_revenue",
        "usage_change_pct",
    )

    @property
    def feature_columns(self) -> tuple[str, ...]:
        """All predictive feature columns (excludes customer_id and target)."""
        return self.numeric_features + self.categorical_features

    @property
    def required_input_columns(self) -> tuple[str, ...]:
        """Columns required when scoring uploaded customer CSVs."""
        return (self.id_column,) + self.feature_columns


@dataclass(frozen=True)
class AppConfig:
    """Top-level application configuration container."""

    app_name: str = "Customer Health Predictor for SaaS"
    version: str = "0.1.0"
    random_seed: int = 42
    log_level: str = "INFO"
    paths: PathsConfig = field(default_factory=PathsConfig)
    health_thresholds: HealthThresholds = field(default_factory=HealthThresholds)
    schema: SchemaConfig = field(default_factory=SchemaConfig)


# Shared default configuration instance
CONFIG = AppConfig()


def ensure_project_directories(paths: PathsConfig = CONFIG.paths) -> None:
    """Create standard project runtime directories if they do not exist."""
    for directory in (
        paths.data_dir,
        paths.raw_data_dir,
        paths.processed_data_dir,
        paths.sample_data_dir,
        paths.artifacts_dir,
        paths.notebooks_dir,
        paths.reports_dir,
        paths.logs_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
