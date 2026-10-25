"""Layer 1 inference: `python -m dfd.infer <video or folder> --checkpoint <path> --out <json>` (see dfd.infer.schema for the output)."""
from dfd.infer.predict import Predictor, sidecar_path
from dfd.infer.schema import SCHEMA_VERSION, SchemaError, validate_document, validate_result

__all__ = ["Predictor", "sidecar_path", "SCHEMA_VERSION", "SchemaError", "validate_document", "validate_result"]
