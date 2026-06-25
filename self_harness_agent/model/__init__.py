"""Model clients (real OpenAI-compatible endpoint + test stubs)."""

from .stub import RandomStubModel, StubModel

__all__ = ["StubModel", "RandomStubModel", "ModelClient"]


def __getattr__(name):
    # Lazy import so importing the package never requires network/http setup.
    if name == "ModelClient":
        from .client import ModelClient

        return ModelClient
    raise AttributeError(name)
