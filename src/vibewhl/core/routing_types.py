"""Leaf send-routing types and normalization helpers shared by session and dawproject."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "SendRoute",
    "SendsSpec",
    "_normalize_sends",
]


@dataclass
class SendRoute:
    """A Send from a Track/Bus to another Bus/Aux with routing options.

    - ``pre_fader=True`` taps the channel before its fader (gain/width/pan and
      volume automation), so fader moves do not change the send level.
    - ``sidechain_only=True`` routes the signal only into the target's
      sidechain/trigger path (level-0) without adding audible signal to the
      target bus.
    """

    target: str = ""
    gain_db: float = 0.0
    pre_fader: bool = False
    sidechain_only: bool = False

    def __post_init__(self) -> None:
        self.target = str(self.target)
        self.gain_db = float(self.gain_db)
        self.pre_fader = bool(self.pre_fader)
        self.sidechain_only = bool(self.sidechain_only)


SendsSpec = Mapping[str, Any] | Sequence[SendRoute] | None


def _normalize_sends(sends: SendsSpec) -> dict[str, SendRoute]:
    """Normalize dict/sequence send specifications into ordered SendRoutes."""
    out: dict[str, SendRoute] = {}
    if sends is None:
        return out
    if isinstance(sends, Mapping):
        for key, value in sends.items():
            key_s = str(key)
            if isinstance(value, SendRoute):
                route = SendRoute(
                    target=value.target or key_s,
                    gain_db=value.gain_db,
                    pre_fader=value.pre_fader,
                    sidechain_only=value.sidechain_only,
                )
                out[route.target] = route
            elif isinstance(value, (int, float, np.floating)):
                out[key_s] = SendRoute(target=key_s, gain_db=float(value))
            elif isinstance(value, (tuple, list)) and len(value) >= 1:
                # Convenience tuple form: (gain_db, pre_fader[, sidechain_only])
                gain = float(value[0])
                pre = bool(value[1]) if len(value) > 1 else False
                sc = bool(value[2]) if len(value) > 2 else False
                out[key_s] = SendRoute(
                    target=key_s, gain_db=gain, pre_fader=pre, sidechain_only=sc
                )
            elif isinstance(value, Mapping):
                route = SendRoute(
                    target=str(value.get("target", key_s) or key_s),
                    gain_db=float(value.get("gain_db", value.get("gain", 0.0))),
                    pre_fader=bool(value.get("pre_fader", value.get("pre", False))),
                    sidechain_only=bool(
                        value.get("sidechain_only", value.get("sidechain", False))
                    ),
                )
                out[route.target] = route
            else:
                raise TypeError(
                    f"Invalid send spec for '{key}': {type(value).__name__}"
                )
        return out
    for item in sends:
        if not isinstance(item, SendRoute):
            raise TypeError(
                f"sends sequence must contain SendRoute, got {type(item).__name__}"
            )
        route = SendRoute(
            target=item.target,
            gain_db=item.gain_db,
            pre_fader=item.pre_fader,
            sidechain_only=item.sidechain_only,
        )
        out[route.target] = route
    return out
