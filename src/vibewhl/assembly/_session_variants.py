"""Mix-variant rendering and incremental mix-graph cache helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from vibewhl.assembly._render_plan import resolve_render_plan
from vibewhl.assembly._session_models import RenderBundle
from vibewhl.assembly._session_render_export import _stage_and_publish_render_outputs
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer, ClipGuard
from vibewhl.core.dither import DitherMode
from vibewhl.core.export import ExportConfig, ExportMetadata
from vibewhl.core.timeline import Timeline
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import DeliveryPreset, MasterLook, MasterPipeline
from vibewhl.fx.reverb import _MAX_AUTO_TAIL_SEC

if TYPE_CHECKING:
    from vibewhl.assembly.session import Session


def _node_curves_equal(
    owner_kind: str,
    owner: str,
    param_curves: dict[tuple[Any, ...], np.ndarray],
    fx_curves: dict[tuple[str, str, int], dict[str, np.ndarray]],
    base_param_curves: dict[tuple[Any, ...], np.ndarray],
    base_fx_curves: dict[tuple[str, str, int], dict[str, np.ndarray]],
) -> bool:
    """Return True if all evaluated param and FX modulation curves for (owner_kind, owner) match."""
    cur_p = {
        k: v
        for k, v in param_curves.items()
        if len(k) >= 2 and k[0] == owner_kind and k[1] == owner
    }
    base_p = {
        k: v
        for k, v in base_param_curves.items()
        if len(k) >= 2 and k[0] == owner_kind and k[1] == owner
    }
    if cur_p.keys() != base_p.keys():
        return False
    for k, arr in cur_p.items():
        if not np.array_equal(arr, base_p[k]):
            return False

    cur_f = {k: v for k, v in fx_curves.items() if k[0] == owner_kind and k[1] == owner}
    base_f = {
        k: v for k, v in base_fx_curves.items() if k[0] == owner_kind and k[1] == owner
    }
    if cur_f.keys() != base_f.keys():
        return False
    for k, pmap in cur_f.items():
        base_pmap = base_f[k]
        if pmap.keys() != base_pmap.keys():
            return False
        for pk, arr in pmap.items():
            if not np.array_equal(arr, base_pmap[pk]):
                return False
    return True


class MixGraphCacheState:
    """Tracks incremental mix-graph reuse across MixVariant renders."""

    def __init__(
        self,
        session: Session,
        total: int,
        active_tracks: set[str],
        active_buses: set[str],
        *,
        base_cache: dict[str, Any] | None,
        out_cache: dict[str, Any] | None,
        pdc_plan: dict[str, Any] | None = None,
    ) -> None:
        self.session = session
        self.total = total
        self.out_cache = out_cache
        self.pdc_plan = pdc_plan
        base_pdc = base_cache.get("pdc_plan") if base_cache is not None else None
        pdc_total_ok = (base_pdc is None and pdc_plan is None) or (
            base_pdc is not None
            and pdc_plan is not None
            and base_pdc.get("max_graph_lat") == pdc_plan.get("max_graph_lat")
        )
        self.use_cache = (
            base_cache is not None and base_cache.get("total") == total and pdc_total_ok
        )
        self.base_track_cache: dict[str, dict[str, Any]] = (
            base_cache["track_cache"]
            if self.use_cache and base_cache is not None
            else {}
        )
        self.base_bus_cache: dict[str, dict[str, Any]] = (
            base_cache["bus_cache"] if self.use_cache and base_cache is not None else {}
        )
        self.base_source_cache: dict[str, AudioBuffer] = (
            base_cache["source_cache"]
            if self.use_cache and base_cache is not None
            else {}
        )
        self.base_param_curves: dict[tuple[Any, ...], np.ndarray] = (
            base_cache["param_curves"]
            if self.use_cache and base_cache is not None
            else {}
        )
        self.base_fx_curves: dict[tuple[str, str, int], dict[str, np.ndarray]] = (
            base_cache["fx_curves"] if self.use_cache and base_cache is not None else {}
        )
        self.base_bus_contributors: dict[str, set[tuple[str, str]]] = (
            base_cache["bus_contributors"]
            if self.use_cache and base_cache is not None
            else {}
        )
        self.base_sc_contributors: dict[str, set[tuple[str, str]]] = (
            base_cache["sc_contributors"]
            if self.use_cache and base_cache is not None
            else {}
        )
        self.changed_nodes: set[tuple[str, str]] = set()
        if self.use_cache and base_cache is not None:
            for tn in base_cache["active_tracks"] ^ active_tracks:
                self.changed_nodes.add(("track", tn))
            for bn in base_cache["active_buses"] ^ active_buses:
                self.changed_nodes.add(("bus", bn))
            if base_pdc is not None and pdc_plan is not None:
                b_tlat = base_pdc.get("track_out_lat", {})
                c_tlat = pdc_plan.get("track_out_lat", {})
                for tn in set(b_tlat) | set(c_tlat):
                    if b_tlat.get(tn, 0) != c_tlat.get(tn, 0):
                        self.changed_nodes.add(("track", tn))
                b_bin = base_pdc.get("bus_in_lat", {})
                c_bin = pdc_plan.get("bus_in_lat", {})
                b_bout = base_pdc.get("bus_out_lat", {})
                c_bout = pdc_plan.get("bus_out_lat", {})
                for bn in set(b_bin) | set(c_bin) | set(b_bout) | set(c_bout):
                    if b_bin.get(bn, 0) != c_bin.get(bn, 0) or b_bout.get(
                        bn, 0
                    ) != c_bout.get(bn, 0):
                        self.changed_nodes.add(("bus", bn))

        self.cur_track_cache: dict[str, dict[str, Any]] = {}
        self.cur_bus_cache: dict[str, dict[str, Any]] = {}
        self.cur_bus_contributors: dict[str, set[tuple[str, str]]] = {
            b_name: set() for b_name in session.buses
        }
        self.cur_sc_contributors: dict[str, set[tuple[str, str]]] = {}

    def sidechain_triggers_changed(self, owner_kind: str, owner: str) -> bool:
        for sc_route in self.session.sidechains:
            if self.session._resolve_sidechain_target_node(sc_route.target) != (
                owner_kind,
                owner,
            ):
                continue
            if sc_route.trigger_tap is None and (
                sc_route.trigger in self.cur_sc_contributors
                or sc_route.trigger in self.base_sc_contributors
            ):
                cur_sc = self.cur_sc_contributors.get(sc_route.trigger, set())
                base_sc = self.base_sc_contributors.get(sc_route.trigger, set())
                if cur_sc != base_sc or any(c in self.changed_nodes for c in cur_sc):
                    return True
            t_kind, t_val = self.session._parse_trigger_spec(
                sc_route.trigger,
                trigger_tap=sc_route.trigger_tap,
                default_track_tap="post_fx",
            )
            if t_kind in ("pre_fx", "post_fx"):
                if ("track", str(t_val)) in self.changed_nodes:
                    return True
            elif t_kind == "bus":
                if ("bus", str(t_val)) in self.changed_nodes:
                    return True
            else:
                return True
        return False

    def try_reuse_track(
        self,
        node_name: str,
        param_curves: dict[tuple[Any, ...], np.ndarray],
        fx_curves: dict[tuple[str, str, int], dict[str, np.ndarray]],
    ) -> dict[str, Any] | None:
        if not self.use_cache:
            return None
        cached = self.base_track_cache.get(node_name)
        if (
            cached is not None
            and ("track", node_name) not in self.changed_nodes
            and not self.sidechain_triggers_changed("track", node_name)
            and _node_curves_equal(
                "track",
                node_name,
                param_curves,
                fx_curves,
                self.base_param_curves,
                self.base_fx_curves,
            )
        ):
            return cached
        return None

    def try_reuse_bus(
        self,
        b_name: str,
        param_curves: dict[tuple[Any, ...], np.ndarray],
        fx_curves: dict[tuple[str, str, int], dict[str, np.ndarray]],
    ) -> dict[str, Any] | None:
        if not self.use_cache:
            return None
        cached = self.base_bus_cache.get(b_name)
        if cached is None or ("bus", b_name) in self.changed_nodes:
            return None
        cur_in = self.cur_bus_contributors.get(b_name, set())
        base_in = self.base_bus_contributors.get(b_name, set())
        cur_sc_in = self.cur_sc_contributors.get(b_name, set())
        base_sc_in = self.base_sc_contributors.get(b_name, set())
        if (
            cur_in == base_in
            and not any(c in self.changed_nodes for c in cur_in)
            and cur_sc_in == base_sc_in
            and not any(c in self.changed_nodes for c in cur_sc_in)
            and not self.sidechain_triggers_changed("bus", b_name)
            and _node_curves_equal(
                "bus",
                b_name,
                param_curves,
                fx_curves,
                self.base_param_curves,
                self.base_fx_curves,
            )
        ):
            return cached
        return None

    def mark_changed(self, kind: str, name: str) -> None:
        if self.use_cache:
            self.changed_nodes.add((kind, name))

    def record_track(
        self,
        node_name: str,
        *,
        stem: AudioBuffer,
        post_fx: AudioBuffer,
        pre_fader: AudioBuffer | None,
        post_fader_unpanned: AudioBuffer | None,
    ) -> None:
        if self.out_cache is not None:
            self.cur_track_cache[node_name] = {
                "stem": stem,
                "post_fx": post_fx,
                "pre_fader": pre_fader,
                "post_fader_unpanned": post_fader_unpanned,
            }

    def record_bus(
        self,
        b_name: str,
        *,
        buf: AudioBuffer,
        pre_fader: AudioBuffer,
        post_fader_unpanned: AudioBuffer | None,
        pre_fx: AudioBuffer | None = None,
    ) -> None:
        if self.out_cache is not None:
            self.cur_bus_cache[b_name] = {
                "buf": buf,
                "pre_fader": pre_fader,
                "post_fader_unpanned": post_fader_unpanned,
                "pre_fx": pre_fx,
            }

    def finalize_out_cache(
        self,
        *,
        active_tracks: set[str],
        active_buses: set[str],
        tracks_to_master: set[str],
        buses_to_master: set[str],
        source_cache: dict[str, AudioBuffer],
        rendered_post_fx: dict[str, AudioBuffer],
        rendered_stems: dict[str, AudioBuffer],
        rendered_buses: dict[str, AudioBuffer],
        sidechain_trigger_accum: dict[str, AudioBuffer],
        param_curves: dict[tuple[Any, ...], np.ndarray],
        fx_curves: dict[tuple[str, str, int], dict[str, np.ndarray]],
        mix_raw: AudioBuffer,
    ) -> None:
        if self.out_cache is None:
            return
        self.out_cache.update(
            {
                "total": self.total,
                "active_tracks": active_tracks,
                "active_buses": active_buses,
                "tracks_to_master": tracks_to_master,
                "buses_to_master": buses_to_master,
                "source_cache": source_cache,
                "rendered_post_fx": rendered_post_fx,
                "rendered_stems": rendered_stems,
                "rendered_buses": rendered_buses,
                "sidechain_trigger_accum": sidechain_trigger_accum,
                "track_cache": self.cur_track_cache,
                "bus_cache": self.cur_bus_cache,
                "bus_contributors": self.cur_bus_contributors,
                "sc_contributors": self.cur_sc_contributors,
                "param_curves": param_curves,
                "fx_curves": fx_curves,
                "mix_raw": mix_raw,
                "pdc_plan": self.pdc_plan,
            }
        )


def render_session_variants(
    session: Session,
    *,
    plan: Any,
    tl: Timeline,
    total: int,
    render_total: int,
    out_root: Path,
    mod_entries: list[Any],
    bus_order: list[str],
    effective_post: FXChain | None,
    base_mix_raw_untrimmed: AudioBuffer,
    base_stems_untrimmed: dict[str, AudioBuffer],
    base_buses_untrimmed: dict[str, AudioBuffer],
    base_graph_cache: dict[str, Any] | None,
    param_curves: dict[tuple[Any, ...], np.ndarray],
    fx_curves: dict[tuple[str, str, int], dict[str, np.ndarray]],
    validated_fps: dict[str, tuple[int, str]],
    custom_master_bus: Any,
    target_lufs: float | None,
    ceiling_dbtp: float | None,
    delivery_preset: str | DeliveryPreset | None,
    master_look: str | MasterLook | FXChain | None,
    master_chain: Any,
    bypass_mastering: bool,
    save_bus_stems: bool | Sequence[str],
    write_report: bool,
    write_stem_diagnostics: bool,
    report_curve_mode: Any,
    export_m4a: bool,
    m4a_bitrate: str,
    m4a_codec: str,
    m4a_max_peak_dbfs: float | None,
    mix_subtype: str,
    stem_subtype: str,
    wav_subtype: str | None,
    dither: DitherMode,
    dither_seed: int | None,
    clip_guard: ClipGuard,
    preserve_tail: bool,
    tail_sec: float | None,
    use_multi_export: bool,
    mix_export_plan: list[tuple[str, str, ExportConfig, ExportMetadata | None]],
    stem_export_plan: list[tuple[str, str, ExportConfig, ExportMetadata | None]],
    bus_export_plan: list[tuple[str, str, ExportConfig, ExportMetadata | None]],
    estimate_chain_tail_sec: Any,
    trim_tail_silence: Any,
    export_date: str | None = None,
) -> dict[str, RenderBundle]:
    """Render all requested MixVariants reusing cached stems, buses, and validation."""
    variant_bundles: dict[str, RenderBundle] = {}
    if not plan.variants:
        return variant_bundles

    variants_root = out_root / "variants"
    base_track_mutes = {k: t.mute for k, t in session.tracks.items()}
    base_bus_mutes = {k: b.mute for k, b in session.buses.items()}

    for var in plan.variants:
        var_track_mutes = dict(base_track_mutes)
        var_bus_mutes = dict(base_bus_mutes)
        if var.include_tracks is not None:
            inc = set(var.include_tracks)
            for k in var_track_mutes:
                if k not in inc:
                    var_track_mutes[k] = True
        if var.exclude_tracks is not None:
            for k in var.exclude_tracks:
                if k in var_track_mutes:
                    var_track_mutes[k] = True
        if var.mute_buses is not None:
            for b in var.mute_buses:
                if b in var_bus_mutes:
                    var_bus_mutes[b] = True

        var_look = var.master_look if var.master_look is not None else master_look
        var_chain = var.master_chain if var.master_chain is not None else master_chain
        if var.master_chain is not None and var.master_look is None:
            var_look = None
        elif var.master_look is not None and var.master_chain is None:
            var_chain = None

        var_post_arg = (
            var.post_master_fx if var.post_master_fx is not None else effective_post
        )
        var_plan = resolve_render_plan(
            session,
            target_lufs=(
                var.target_lufs if var.target_lufs is not None else target_lufs
            ),
            ceiling_dbtp=(
                var.ceiling_dbtp if var.ceiling_dbtp is not None else ceiling_dbtp
            ),
            delivery_preset=(
                var.delivery_preset
                if var.delivery_preset is not None
                else delivery_preset
            ),
            master_look=var_look,
            master_chain=var_chain,
            bypass_mastering=(
                var.bypass_mastering
                if var.bypass_mastering is not None
                else bypass_mastering
            ),
            post_master_fx=var_post_arg,
            save_bus_stems=save_bus_stems,
            mix_subtype=mix_subtype,
            stem_subtype=stem_subtype,
            wav_subtype=wav_subtype,
            dither=dither,
            clip_guard=clip_guard,
            preserve_tail=preserve_tail,
            tail_sec=tail_sec,
            variants=None,
        )
        var_effective_post = var_plan.effective_post_master_fx

        if var_plan.tail_sec is not None:
            var_tail_sec = float(var_plan.tail_sec)
        elif var_plan.preserve_tail:
            v_track_tail = max(
                (estimate_chain_tail_sec(t.fx) for t in session.tracks.values()),
                default=0.0,
            )
            v_bus_tail = max(
                (estimate_chain_tail_sec(b.fx) for b in session.buses.values()),
                default=0.0,
            )
            v_master_tail = estimate_chain_tail_sec(
                session.master_fx
            ) + estimate_chain_tail_sec(var_effective_post)
            var_tail_sec = min(
                _MAX_AUTO_TAIL_SEC,
                max(v_track_tail, v_bus_tail) + v_master_tail,
            )
        else:
            var_tail_sec = 0.0
        var_tail_samples = (
            math.ceil(var_tail_sec * SAMPLE_RATE) if var_tail_sec > 0.0 else 0
        )
        var_render_total = total + var_tail_samples

        mutes_unchanged = (
            var_track_mutes == base_track_mutes and var_bus_mutes == base_bus_mutes
        )
        if mutes_unchanged and var_render_total == render_total:
            var_mix_raw = base_mix_raw_untrimmed
            var_stems = dict(base_stems_untrimmed)
            var_buses = dict(base_buses_untrimmed)
            var_param_curves = param_curves
            var_fx_curves = fx_curves
            if var_effective_post is not effective_post:
                var_mod_entries = session._collect_modulation_entries(
                    tl, post_master_fx=var_effective_post
                )
                _, var_post_fx_c = session._build_curves(
                    tl,
                    var_render_total,
                    source_cache=(
                        base_graph_cache["source_cache"]
                        if base_graph_cache is not None
                        else {}
                    ),
                    entries=var_mod_entries,
                    post_master_fx=var_effective_post,
                    rendered_post_fx=(
                        base_graph_cache["rendered_post_fx"]
                        if base_graph_cache is not None
                        else {}
                    ),
                    rendered_buses=base_buses_untrimmed,
                    rendered_stems=base_stems_untrimmed,
                    sidechain_trigger_accum=(
                        base_graph_cache["sidechain_trigger_accum"]
                        if base_graph_cache is not None
                        else {}
                    ),
                    target_nodes={("post_master", "post_master")},
                )
                var_fx_curves = {**fx_curves, **var_post_fx_c}
        else:
            var_mod_entries = (
                mod_entries
                if var_effective_post is effective_post
                else session._collect_modulation_entries(
                    tl, post_master_fx=var_effective_post
                )
            )
            var_bus_order = (
                bus_order
                if var_effective_post is effective_post
                else session._bus_order(tl, entries=var_mod_entries)
            )
            var_mute_overrides: dict[tuple[str, str], bool] = {
                **{("track", k): m for k, m in var_track_mutes.items()},
                **{("bus", k): m for k, m in var_bus_mutes.items()},
            }
            var_captured: dict[str, Any] = {}
            var_mix_raw, var_stems, var_buses = session._render_mix_graph(
                tl,
                var_render_total,
                bus_order=var_bus_order,
                mod_entries=var_mod_entries,
                post_master_fx=var_effective_post,
                out_curves=var_captured,
                validated_fingerprints=validated_fps or None,
                mute_overrides=var_mute_overrides,
                base_cache=(
                    base_graph_cache if var_render_total == render_total else None
                ),
            )
            var_param_curves = var_captured.get("param", {})
            var_fx_curves = var_captured.get("fx", {})

        var_pipeline = MasterPipeline(
            target_lufs=var_plan.target_lufs,
            ceiling_dbtp=var_plan.ceiling_dbtp,
            master_look=var_plan.resolved_look,
            master_chain=var_plan.effective_master_chain,
            master_width=session.master_width,
            master_gain_db=session.master_gain_db,
            post_master_fx=var_effective_post,
            bypass_mastering=var_plan.bypass_mastering,
        )
        var_mix_mastered, var_true_peak = var_pipeline.process_with_true_peak(
            var_mix_raw,
            width_curve=var_param_curves.get(("master", "master", "width", None)),
            gain_db_curve=var_param_curves.get(("master", "master", "gain_db", None)),
            post_fx_curves=session._fx_curves_for(
                var_fx_curves, "post_master", "post_master"
            ),
            timeline=tl,
            master_bus_fn=custom_master_bus,
            warning_stacklevel=4,
            lufs_measure_samples=total if var_tail_samples > 0 else None,
        )

        if (
            var_plan.preserve_tail
            and var_plan.tail_sec is None
            and var_tail_samples > 0
        ):
            v_trimmed_len = trim_tail_silence(
                var_mix_mastered, total, threshold_db=-80.0
            )
            if v_trimmed_len < var_mix_mastered.num_samples:
                var_mix_mastered = var_mix_mastered.pad_or_trim(v_trimmed_len)
                var_stems = {
                    k: v.pad_or_trim(v_trimmed_len) for k, v in var_stems.items()
                }
                var_buses = {
                    k: v.pad_or_trim(v_trimmed_len) for k, v in var_buses.items()
                }

        var_out_root = variants_root / var.name
        var_stems_dir = var_out_root / "stems"
        var_mix_override: str | None = None
        if getattr(var, "filename_template", None):
            from vibewhl.core._wildcards import (
                WildcardContext,
                format_bitdepth,
                resolve_wildcard_template,
            )

            var_mix_override = resolve_wildcard_template(
                str(var.filename_template),
                WildcardContext(
                    project=session.title or "mix",
                    variant=var.name,
                    tempo=session.bpm,
                    date=export_date or "",
                    format="wav",
                    samplerate=var_mix_mastered.sample_rate,
                    bitdepth=format_bitdepth(var_plan.effective_mix_subtype),
                ),
                root_dir=var_out_root,
                default_ext=".wav",
            )
        var_mix_export_plan = (
            [
                (
                    var_mix_override if idx == 0 else k,
                    var_mix_override if idx == 0 else fn,
                    cfg,
                    meta,
                )
                for idx, (k, fn, cfg, meta) in enumerate(mix_export_plan)
            ]
            if (use_multi_export and var_mix_override is not None)
            else mix_export_plan
        )
        var_published = _stage_and_publish_render_outputs(
            out_root=var_out_root,
            stems_dir=var_stems_dir,
            export_date=export_date,
            mix_mastered=var_mix_mastered,
            rendered_stems=var_stems,
            rendered_buses=var_buses,
            save_bus_stems=save_bus_stems,
            write_report=write_report,
            write_stem_diagnostics=write_stem_diagnostics,
            report_curve_mode=report_curve_mode,
            master_true_peak=var_true_peak,
            export_m4a=export_m4a,
            m4a_bitrate=m4a_bitrate,
            m4a_codec=m4a_codec,
            m4a_max_peak_dbfs=m4a_max_peak_dbfs,
            effective_mix_subtype=var_plan.effective_mix_subtype,
            stem_subtype=stem_subtype,
            norm_dither=var_plan.norm_dither,
            dither_seed=dither_seed,
            clip_guard=clip_guard,
            use_multi_export=use_multi_export,
            mix_export_plan=var_mix_export_plan,
            stem_export_plan=stem_export_plan,
            bus_export_plan=bus_export_plan,
            mix_filename_override=var_mix_override,
            wildcard_project=session.title or "mix",
            wildcard_tempo=session.bpm,
            wildcard_variant=var.name,
        )
        variant_bundles[var.name] = RenderBundle(
            mix=var_published.mix_mastered,
            stems=var_stems,
            mix_path=var_published.mix_path,
            stems_dir=var_stems_dir,
            bus_stems=var_buses,
            bus_stems_dir=var_published.bus_stems_dir,
            report=var_published.report,
            report_path=var_published.report_path,
            mix_m4a_path=var_published.mix_m4a_path,
            report_diff=var_published.report_diff,
            report_diff_path=var_published.report_diff_path,
            exports=var_published.exports,
            stem_exports=var_published.stem_exports,
            stem_reports=var_published.stem_reports,
            masking_matrix=var_published.masking_matrix,
            stem_diagnostics_path=var_published.stem_diagnostics_path,
            variants={},
        )

    return variant_bundles
