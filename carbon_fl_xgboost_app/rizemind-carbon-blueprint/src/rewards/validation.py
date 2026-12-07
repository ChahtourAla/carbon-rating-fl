"""Exact replay parity checks, independent of models and participant names."""

from .schema import require


def verify_training_parity(baseline, captured):
    """No tolerances: evidence capture must leave all training results unchanged."""
    checks = (
        "status",
        "completed_rounds",
        "best_round",
        "final_model",
        "best_model",
        "validation_history",
        "round_model_sha256",
        "round_predictions",
    )
    for name in checks:
        require(
            getattr(baseline, name) == getattr(captured, name),
            f"training parity failed: {name}",
        )
    return tuple(checks)
