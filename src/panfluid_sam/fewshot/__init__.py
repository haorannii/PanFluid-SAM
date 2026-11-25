"""Training-free support/query few-shot inference utilities."""

from .protosam_assets import validate_protosam_assets
from .universeg import run_universeg_validation

__all__ = ["run_universeg_validation", "validate_protosam_assets"]
