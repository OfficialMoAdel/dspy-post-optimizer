"""Pure leaf text predicates and string utilities (zero app-layer dependencies)."""


def is_free_model_id(model_id: str) -> bool:
    """Return True if an OpenRouter model ID refers to a free-tier model."""
    lower = (model_id or "").strip().lower()
    return lower == "openrouter/openrouter/free" or lower.endswith(":free")
