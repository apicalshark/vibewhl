"""Shared stage-chain protocol and parity tests for FXChain and MidiFXChain."""

from __future__ import annotations

import contextlib
from typing import Any

import pytest

from vibewhl import FXChain, NoteEvent
from vibewhl.core._chain_protocol import (
    StageChainMixin,
    StageChainProtocol,
    StageProtocol,
)
from vibewhl.core.midi_fx import MidiFXChain, MidiFXStage
from vibewhl.fx.chain import FXStage

REQUIRED_SHARED_METHODS: tuple[str, ...] = (
    "get_stage",
    "insert_stage",
    "remove_stage",
    "replace_stage",
    "move_stage",
    "reorder_stage",
    "reorder",
    "bypass_stage",
    "bypass",
    "clear_stages",
    "set_enabled",
    "set_stage_param",
    "set_stage",
    "inspect",
    "stage_method_names",
    "__iter__",
)


def _build_fx_chain() -> FXChain:
    return FXChain().highpass(80.0).gain(3.0).lowpass(12000.0)


def _build_midi_chain() -> MidiFXChain:
    return (
        MidiFXChain(seed=7)
        .chord_generator(intervals=(0, 4, 7))
        .velocity_processor(offset=10)
        .note_length(scale=0.5)
    )


@pytest.mark.parametrize("chain_cls", [FXChain, MidiFXChain])
def test_chain_classes_implement_shared_protocol_and_methods(
    chain_cls: type[Any],
) -> None:
    assert issubclass(chain_cls, StageChainMixin)
    chain = chain_cls()
    assert isinstance(chain, StageChainProtocol)
    for method_name in REQUIRED_SHARED_METHODS:
        assert hasattr(chain, method_name), (
            f"{chain_cls.__name__} missing {method_name}"
        )
        assert callable(getattr(chain, method_name))

    methods = chain_cls.stage_method_names()
    assert isinstance(methods, frozenset)
    assert len(methods) > 0
    for non_stage in (
        "bypass",
        "bypass_stage",
        "reorder",
        "reorder_stage",
        "inspect",
        "clear_stages",
    ):
        assert non_stage not in methods


@pytest.mark.parametrize(
    ("factory", "stage_cls"),
    [
        (_build_fx_chain, FXStage),
        (_build_midi_chain, MidiFXStage),
    ],
)
def test_shared_stage_crud_aliases_iteration_and_inspect(
    factory: Any,
    stage_cls: type[Any],
) -> None:
    chain = factory()
    assert len(chain) == 3

    # __iter__ yields stages in order and each stage conforms to StageProtocol
    iterated = list(chain)
    assert len(iterated) == 3
    assert all(isinstance(st, stage_cls) for st in iterated)
    assert all(isinstance(st, StageProtocol) for st in iterated)

    # inspect() shape parity across FXChain and MidiFXChain
    info = chain.inspect()
    assert isinstance(info, list)
    assert len(info) == 3
    for idx, entry in enumerate(info):
        assert entry["index"] == idx
        assert isinstance(entry["name"], str)
        assert isinstance(entry["enabled"], bool)
        assert "method_name" in entry
        assert isinstance(entry["params"], dict)

    # bypass_stage and backward-compatible bypass() alias
    deprec_ctx = (
        pytest.warns(DeprecationWarning)
        if stage_cls is FXStage
        else contextlib.nullcontext()
    )
    with deprec_ctx:
        assert chain.bypass_stage(0, True) is chain
    assert chain.get_stage(0).enabled is False
    assert chain.bypass(0, False) is chain
    assert chain.get_stage(0).enabled is True
    assert chain.bypass(1) is chain
    assert chain.get_stage(1).enabled is False
    assert chain.set_enabled(1, True) is chain
    assert chain.get_stage(1).enabled is True

    # reorder_stage, reorder, and move_stage
    names_before = [st.name for st in chain]
    reorder_ctx = (
        pytest.warns(DeprecationWarning)
        if stage_cls is FXStage
        else contextlib.nullcontext()
    )
    with reorder_ctx:
        assert chain.reorder_stage(0, 2) is chain
    assert [st.name for st in chain] == [
        names_before[1],
        names_before[2],
        names_before[0],
    ]
    assert chain.reorder(2, 0) is chain
    assert [st.name for st in chain] == names_before
    assert chain.move_stage(1, 0) is chain
    assert [st.name for st in chain] == [
        names_before[1],
        names_before[0],
        names_before[2],
    ]

    with pytest.raises(TypeError):
        chain.move_stage(0, True)  # type: ignore[arg-type]
    with pytest.raises(IndexError):
        chain.move_stage(0, 99)

    # clear_stages() empties the chain and returns self
    assert chain.clear_stages() is chain
    assert len(chain) == 0
    assert chain.inspect() == []


def test_fxchain_and_midifxchain_replace_and_remove_semantics() -> None:
    # FXChain.remove_stage returns removed FXStage; replace_stage returns new FXStage
    fx = _build_fx_chain()
    fx_replacement = fx.replace_stage(1, FXChain().gain(-6.0), name="trim")
    assert isinstance(fx_replacement, FXStage)
    assert fx.get_stage(1) is fx_replacement
    assert fx.inspect()[1]["name"] == "trim"
    assert fx.inspect()[1]["mix"] == pytest.approx(1.0)
    assert fx.inspect()[1]["params"]["gain_db"] == pytest.approx(-6.0)

    removed_fx = fx.remove_stage("trim")
    assert removed_fx is fx_replacement
    assert len(fx) == 2

    # MidiFXChain.remove_stage preserves returning self; replace_stage returns new MidiFXStage
    midi = _build_midi_chain()
    midi_replacement = midi.replace_stage(
        1,
        MidiFXChain().velocity_processor(offset=-5),
        name="soften",
    )
    assert isinstance(midi_replacement, MidiFXStage)
    assert midi.get_stage(1) is midi_replacement
    assert midi.inspect()[1]["name"] == "soften"
    assert midi.inspect()[1]["params"]["offset"] == -5

    # Replacing with a callable also works on MidiFXChain
    def _transpose_up(notes: list[NoteEvent]) -> list[NoteEvent]:
        return [n.model_copy(update={"pitch": n.pitch + 2}) for n in notes]

    midi_callable_rep = midi.replace_stage(2, _transpose_up, name="up2")
    assert isinstance(midi_callable_rep, MidiFXStage)
    out = midi.process_notes(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=80)]
    )
    assert [n.pitch for n in out] == [62, 66, 69]

    with pytest.raises(ValueError, match="single-stage MidiFXChain"):
        midi.replace_stage(0, MidiFXChain().note_chop().note_flam())
    with pytest.raises(TypeError, match="Expected MidiFXStage"):
        midi.replace_stage(0, 12345)

    ret = midi.remove_stage("soften")
    assert ret is midi
    assert len(midi) == 2
