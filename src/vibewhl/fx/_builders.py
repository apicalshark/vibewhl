"""Combined fluent FXChain builder mixin."""

from __future__ import annotations

from vibewhl.fx._builders_core import _FXBuilders0Mixin
from vibewhl.fx._builders_creative import _FXBuilders1Mixin
from vibewhl.fx._builders_extra import _FXBuilders3Mixin
from vibewhl.fx._builders_phase3 import _FXBuilders5Mixin
from vibewhl.fx._builders_phase3_b import _FXBuilders6Mixin
from vibewhl.fx._builders_phase4 import _FXBuilders7Mixin
from vibewhl.fx._builders_studio import _FXBuilders2Mixin
from vibewhl.fx._builders_temporal import _FXBuilders4Mixin


class _FXChainBuildersMixin(
    _FXBuilders0Mixin,
    _FXBuilders1Mixin,
    _FXBuilders2Mixin,
    _FXBuilders3Mixin,
    _FXBuilders4Mixin,
    _FXBuilders5Mixin,
    _FXBuilders6Mixin,
    _FXBuilders7Mixin,
):
    """Combined mixin exposing all fluent FXChain stage builders."""
