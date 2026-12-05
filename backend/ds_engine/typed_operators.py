"""Compatibility facade for the typed operator package.

Implementation lives in backend.ds_engine.operators.*; the historical import
path stays stable for existing callers.
"""

from backend.ds_engine.operators import *  # noqa: F401,F403
from backend.ds_engine.operators.base import (  # noqa: F401
    _event_predicate_value_required,
)
from backend.ds_engine.operators.registry import (  # noqa: F401
    TypedOperatorRegistry,
    _register_industry_ds_operators,
)
