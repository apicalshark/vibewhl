"""Declarative multi-job RenderQueue API with isolated worker execution (#41)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from vibewhl.core.errors import (
    AssetNotFoundError,
    ParameterValidationError,
    validate_optional_finite_float,
)
from vibewhl.core.export import ExportFormat

_ALLOWED_RENDER_JOB_KEYS: frozenset[str] = frozenset(
    {
        "script",
        "out",
        "name",
        "format",
        "delivery_preset",
        "master_look",
        "target_lufs",
        "ceiling_dbtp",
        "bypass_mastering",
        "bus_stems",
        "report",
        "stem_diagnostics",
        "tail_mode",
        "sections",
        "section",
        "bars",
        "tracks",
        "variants",
        "render_matrix",
        "click_track",
        "click_gain_db",
        "count_in_bars",
        "allow_external_paths",
        "dry_run",
    }
)


@dataclass(frozen=True)
class RenderJob:
    """A single declarative render job executed by :class:`RenderQueue`."""

    script: Path
    out: Path | None = None
    name: str | None = None
    format: str = "wav"
    delivery_preset: str | None = None
    master_look: str | None = None
    target_lufs: float | None = None
    ceiling_dbtp: float | None = None
    bypass_mastering: bool | None = None
    bus_stems: bool | None = None
    report: bool | None = None
    stem_diagnostics: bool | None = None
    tail_mode: Literal["cut", "leave", "wrap"] | None = None
    sections: bool | tuple[str, ...] | None = None
    section: str | None = None
    bars: str | None = None
    tracks: tuple[str, ...] | None = None
    variants: tuple[str, ...] | None = None
    render_matrix: bool = False
    click_track: bool | None = None
    click_gain_db: float | None = None
    count_in_bars: int | None = None
    allow_external_paths: bool = False
    dry_run: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "script", Path(self.script))
        if self.out is not None:
            object.__setattr__(self, "out", Path(self.out))
        if isinstance(self.sections, Sequence) and not isinstance(
            self.sections, (str, bytes)
        ):
            object.__setattr__(self, "sections", tuple(str(s) for s in self.sections))
        if isinstance(self.tracks, Sequence) and not isinstance(
            self.tracks, (str, bytes)
        ):
            object.__setattr__(self, "tracks", tuple(str(t) for t in self.tracks))
        if isinstance(self.variants, Sequence) and not isinstance(
            self.variants, (str, bytes)
        ):
            object.__setattr__(self, "variants", tuple(str(v) for v in self.variants))
        if self.section is not None and self.bars is not None:
            raise ParameterValidationError(
                "RenderJob cannot combine 'section' and 'bars'.",
                parameter="section",
                value=self.section,
                hint="Specify either 'section' or 'bars', not both.",
            )
        try:
            parsed_fmt = ExportFormat.parse(self.format)
        except Exception as exc:
            raise ParameterValidationError(
                f"Unsupported RenderJob.format {self.format!r}: {exc}",
                parameter="format",
                value=self.format,
                hint="Use a supported format: wav, flac, aiff, ogg, mp3, or m4a.",
            ) from exc
        object.__setattr__(self, "format", parsed_fmt.value)
        object.__setattr__(
            self,
            "target_lufs",
            validate_optional_finite_float("RenderJob.target_lufs", self.target_lufs),
        )
        object.__setattr__(
            self,
            "ceiling_dbtp",
            validate_optional_finite_float("RenderJob.ceiling_dbtp", self.ceiling_dbtp),
        )
        if self.tail_mode is not None and self.tail_mode not in (
            "cut",
            "leave",
            "wrap",
        ):
            raise ParameterValidationError(
                f"Unsupported RenderJob.tail_mode {self.tail_mode!r}.",
                parameter="tail_mode",
                value=self.tail_mode,
                hint="Use one of: cut, leave, wrap.",
            )

    @property
    def display_name(self) -> str:
        return self.name or self.script.stem

    @classmethod
    def from_mapping(
        cls, data: Mapping[str, Any], *, base_dir: Path | None = None
    ) -> RenderJob:
        """Construct a :class:`RenderJob` from a JSON/YAML mapping."""
        unknown_keys = sorted(
            str(k) for k in data if str(k) not in _ALLOWED_RENDER_JOB_KEYS
        )
        if unknown_keys:
            raise ParameterValidationError(
                f"Unknown RenderJob field(s): {', '.join(unknown_keys)}. "
                f"Allowed: {', '.join(sorted(_ALLOWED_RENDER_JOB_KEYS))}.",
                parameter="job",
                value=unknown_keys,
                hint="Remove unknown keys from the render queue job definition.",
            )
        if "script" not in data or not str(data["script"]).strip():
            raise ParameterValidationError(
                "RenderJob mapping requires a non-empty 'script' field.",
                parameter="script",
                value=data.get("script"),
            )
        raw_script = Path(str(data["script"]))
        script_path = (
            (base_dir / raw_script).resolve()
            if (base_dir is not None and not raw_script.is_absolute())
            else raw_script
        )
        raw_out = data.get("out")
        out_path: Path | None = None
        if raw_out is not None and str(raw_out).strip():
            p_out = Path(str(raw_out))
            out_path = (
                (base_dir / p_out).resolve()
                if (base_dir is not None and not p_out.is_absolute())
                else p_out
            )
        sections_raw = data.get("sections")
        sections_val: bool | tuple[str, ...] | None
        if sections_raw is None or isinstance(sections_raw, bool):
            sections_val = sections_raw
        elif isinstance(sections_raw, str):
            sections_val = tuple(
                s.strip() for s in sections_raw.split(",") if s.strip()
            )
        elif isinstance(sections_raw, Sequence):
            sections_val = tuple(str(s) for s in sections_raw)
        else:
            raise ParameterValidationError(
                f"Invalid 'sections' value in render job: {sections_raw!r}",
                parameter="sections",
                value=sections_raw,
            )
        return cls(
            script=script_path,
            out=out_path,
            name=str(data["name"]) if data.get("name") is not None else None,
            format=str(data.get("format", "wav")),
            delivery_preset=(
                str(data["delivery_preset"])
                if data.get("delivery_preset") is not None
                else None
            ),
            master_look=(
                str(data["master_look"])
                if data.get("master_look") is not None
                else None
            ),
            target_lufs=validate_optional_finite_float(
                "RenderJob.target_lufs", data.get("target_lufs")
            ),
            ceiling_dbtp=validate_optional_finite_float(
                "RenderJob.ceiling_dbtp", data.get("ceiling_dbtp")
            ),
            bypass_mastering=(
                bool(data["bypass_mastering"])
                if data.get("bypass_mastering") is not None
                else None
            ),
            bus_stems=(
                bool(data["bus_stems"]) if data.get("bus_stems") is not None else None
            ),
            report=bool(data["report"]) if data.get("report") is not None else None,
            stem_diagnostics=(
                bool(data["stem_diagnostics"])
                if data.get("stem_diagnostics") is not None
                else None
            ),
            tail_mode=data.get("tail_mode"),
            sections=sections_val,
            section=(str(data["section"]) if data.get("section") is not None else None),
            bars=str(data["bars"]) if data.get("bars") is not None else None,
            tracks=(
                tuple(str(t).strip() for t in data["tracks"].split(",") if t.strip())
                if isinstance(data.get("tracks"), str)
                else (
                    tuple(str(t) for t in data["tracks"])
                    if isinstance(data.get("tracks"), Sequence)
                    else None
                )
            ),
            variants=(
                tuple(str(v).strip() for v in data["variants"].split(",") if v.strip())
                if isinstance(data.get("variants"), str)
                else (
                    tuple(str(v) for v in data["variants"])
                    if isinstance(data.get("variants"), Sequence)
                    else None
                )
            ),
            render_matrix=bool(data.get("render_matrix", False)),
            click_track=(
                bool(data["click_track"])
                if data.get("click_track") is not None
                else None
            ),
            click_gain_db=validate_optional_finite_float(
                "RenderJob.click_gain_db", data.get("click_gain_db")
            ),
            count_in_bars=(
                int(data["count_in_bars"])
                if data.get("count_in_bars") is not None
                else None
            ),
            allow_external_paths=bool(data.get("allow_external_paths", False)),
            dry_run=bool(data.get("dry_run", False)),
        )


@dataclass(frozen=True)
class RenderJobResult:
    """Structured outcome of executing one :class:`RenderJob`."""

    name: str
    script: str
    status: Literal["ok", "error", "dry_run"]
    out_dir: str | None = None
    outputs: tuple[str, ...] = ()
    duration_sec: float = 0.0
    error: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "script": self.script,
            "status": self.status,
            "out_dir": self.out_dir,
            "outputs": list(self.outputs),
            "duration_sec": round(self.duration_sec, 4),
            "error": self.error,
        }
        if self.payload:
            out["payload"] = self.payload
        return out


@dataclass(frozen=True)
class RenderQueueSummary:
    """Aggregated summary returned by :meth:`RenderQueue.run`."""

    total: int
    succeeded: int
    failed: int
    dry_run: bool
    results: tuple[RenderJobResult, ...]

    @property
    def ok(self) -> bool:
        return self.failed == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "total": self.total,
            "succeeded": self.succeeded,
            "failed": self.failed,
            "dry_run": self.dry_run,
            "results": [r.to_dict() for r in self.results],
        }


def _build_render_cli_args(job: RenderJob, *, force_dry_run: bool) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "vibewhl",
        "render",
        str(job.script),
        "--json",
        "--quiet",
    ]
    if job.out is not None:
        cmd.extend(["-o", str(job.out)])
    if job.format and job.format.lower() != "wav":
        cmd.extend(["--format", job.format])
    if job.delivery_preset is not None:
        cmd.extend(["--delivery-preset", job.delivery_preset])
    if job.master_look is not None:
        cmd.extend(["--master-look", job.master_look])
    if job.target_lufs is not None:
        cmd.extend(["--target-lufs", str(job.target_lufs)])
    if job.ceiling_dbtp is not None:
        cmd.extend(["--ceiling-dbtp", str(job.ceiling_dbtp)])
    if job.bypass_mastering is True:
        cmd.append("--bypass-mastering")
    elif job.bypass_mastering is False:
        cmd.append("--no-bypass-mastering")
    if job.bus_stems is True:
        cmd.append("--bus-stems")
    elif job.bus_stems is False:
        cmd.append("--no-bus-stems")
    if job.report is True:
        cmd.append("--report")
    elif job.report is False:
        cmd.append("--no-report")
    if job.stem_diagnostics is True:
        cmd.append("--stem-diagnostics")
    elif job.stem_diagnostics is False:
        cmd.append("--no-stem-diagnostics")
    if job.tail_mode is not None:
        cmd.extend(["--tail-mode", job.tail_mode])
    if job.sections is True:
        cmd.append("--all-sections")
    elif isinstance(job.sections, tuple) and job.sections:
        cmd.extend(["--sections", ",".join(job.sections)])
    if job.section is not None:
        cmd.extend(["--section", job.section])
    if job.bars is not None:
        cmd.extend(["--bars", job.bars])
    if job.tracks:
        cmd.extend(["--tracks", ",".join(job.tracks)])
    if job.variants:
        cmd.extend(["--variants", ",".join(job.variants)])
    if job.render_matrix:
        cmd.append("--render-matrix")
    if job.click_track is True:
        cmd.append("--click-track")
    elif job.click_track is False:
        cmd.append("--no-click-track")
    if job.click_gain_db is not None:
        cmd.extend(["--click-gain-db", str(job.click_gain_db)])
    if job.count_in_bars is not None:
        cmd.extend(["--count-in-bars", str(job.count_in_bars)])
    if job.allow_external_paths:
        cmd.append("--allow-external-paths")
    if force_dry_run or job.dry_run:
        cmd.append("--dry-run")
    return cmd


def _execute_isolated_job(job: RenderJob, *, force_dry_run: bool) -> RenderJobResult:
    """Execute a single render job in an isolated subprocess worker."""
    t0 = time.perf_counter()
    if not job.script.exists() or not job.script.is_file():
        return RenderJobResult(
            name=job.display_name,
            script=str(job.script),
            status="error",
            out_dir=str(job.out) if job.out is not None else None,
            duration_sec=time.perf_counter() - t0,
            error=f"Script not found: {job.script}",
        )

    cmd = _build_render_cli_args(job, force_dry_run=force_dry_run)
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    is_dry = force_dry_run or job.dry_run

    payload: dict[str, Any] = {}
    for raw_stream in (proc.stdout, proc.stderr):
        text = raw_stream.strip()
        if not text:
            continue
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            payload = parsed
            break

    if proc.returncode != 0:
        err_field = payload.get("error")
        msg_field = payload.get("message")
        err_msg: str | None = None
        if isinstance(err_field, dict) and err_field.get("message"):
            err_msg = str(err_field["message"])
        elif isinstance(msg_field, str) and msg_field.strip():
            err_msg = msg_field.strip()
        elif isinstance(err_field, str) and err_field.strip():
            err_msg = err_field.strip()
        if not err_msg:
            err_msg = (
                proc.stderr.strip()
                or proc.stdout.strip()
                or f"Exit code {proc.returncode}"
            )
        return RenderJobResult(
            name=job.display_name,
            script=str(job.script),
            status="error",
            out_dir=str(job.out) if job.out is not None else None,
            duration_sec=elapsed,
            error=str(err_msg),
            payload=payload,
        )

    outputs: list[str] = []
    if is_dry:
        for p in payload.get("resolved_paths", ()):
            outputs.append(str(p))
    else:
        for b in payload.get("bundles", ()):
            if isinstance(b, dict):
                if b.get("mix_path"):
                    outputs.append(str(b["mix_path"]))
                for exp_p in (b.get("exports") or {}).values():
                    if str(exp_p) not in outputs:
                        outputs.append(str(exp_p))

    return RenderJobResult(
        name=job.display_name,
        script=str(job.script),
        status="dry_run" if is_dry else "ok",
        out_dir=str(job.out) if job.out is not None else None,
        outputs=tuple(outputs),
        duration_sec=elapsed,
        payload=payload,
    )


class RenderQueue:
    """Declarative batch render queue executing jobs in isolated subprocess workers."""

    def __init__(self, jobs: Sequence[RenderJob] = ()) -> None:
        self.jobs: list[RenderJob] = list(jobs)

    def add(self, job: RenderJob) -> RenderQueue:
        """Append a :class:`RenderJob` to the queue and return ``self``."""
        self.jobs.append(job)
        return self

    @classmethod
    def from_manifest(cls, path: str | Path) -> RenderQueue:
        """Load a :class:`RenderQueue` from a JSON or YAML manifest file."""
        p = Path(path)
        if not p.exists() or not p.is_file():
            raise AssetNotFoundError(
                f"Render queue manifest not found: {p}",
                path=str(p),
            )
        try:
            raw_text = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ParameterValidationError(
                f"Failed to read render queue manifest '{p}': {exc}",
                parameter="manifest",
                value=str(p),
                hint="Ensure the manifest file is readable UTF-8 JSON or YAML.",
            ) from exc
        suffix = p.suffix.lower()
        data: Any
        if suffix in (".yaml", ".yml"):
            import yaml

            try:
                data = yaml.safe_load(raw_text)
            except yaml.YAMLError as exc:
                raise ParameterValidationError(
                    f"Malformed YAML in render queue manifest '{p}': {exc}",
                    parameter="manifest",
                    value=str(p),
                    hint="Fix the YAML syntax in the render queue manifest.",
                ) from exc
        elif suffix == ".json":
            try:
                data = json.loads(raw_text)
            except json.JSONDecodeError as exc:
                raise ParameterValidationError(
                    f"Malformed JSON in render queue manifest '{p}': {exc}",
                    parameter="manifest",
                    value=str(p),
                    hint="Fix the JSON syntax in the render queue manifest.",
                ) from exc
        else:
            # Try JSON first, fall back to YAML
            try:
                data = json.loads(raw_text)
            except json.JSONDecodeError:
                import yaml

                try:
                    data = yaml.safe_load(raw_text)
                except yaml.YAMLError as exc:
                    raise ParameterValidationError(
                        f"Malformed JSON/YAML in render queue manifest '{p}': {exc}",
                        parameter="manifest",
                        value=str(p),
                        hint="Fix the JSON or YAML syntax in the render queue manifest.",
                    ) from exc

        if isinstance(data, Mapping) and "jobs" in data:
            raw_jobs = data["jobs"]
        elif isinstance(data, list):
            raw_jobs = data
        else:
            raise ParameterValidationError(
                "Render queue manifest must be a list of job objects or a mapping with a 'jobs' list.",
                parameter="manifest",
                value=str(p),
            )
        if not isinstance(raw_jobs, list):
            raise ParameterValidationError(
                "Manifest 'jobs' field must be a list.",
                parameter="jobs",
                value=type(raw_jobs).__name__,
            )

        base_dir = p.resolve().parent
        jobs = [
            RenderJob.from_mapping(item, base_dir=base_dir)
            if isinstance(item, Mapping)
            else cls._reject_invalid_job(item)
            for item in raw_jobs
        ]
        return cls(jobs)

    @staticmethod
    def _reject_invalid_job(item: Any) -> RenderJob:
        raise ParameterValidationError(
            f"Each job in render queue manifest must be a mapping, got {type(item).__name__}.",
            parameter="jobs",
            value=item,
        )

    def run(
        self,
        *,
        max_workers: int = 1,
        fail_fast: bool = False,
        dry_run: bool = False,
    ) -> RenderQueueSummary:
        """Execute all queued jobs in isolated worker subprocesses."""
        if max_workers < 1:
            raise ParameterValidationError(
                f"max_workers must be >= 1, got {max_workers}.",
                parameter="max_workers",
                value=max_workers,
            )
        if not self.jobs:
            return RenderQueueSummary(
                total=0, succeeded=0, failed=0, dry_run=dry_run, results=()
            )

        ordered_results: list[RenderJobResult | None] = [None] * len(self.jobs)
        if max_workers == 1 or fail_fast:
            for idx, job in enumerate(self.jobs):
                res = _execute_isolated_job(job, force_dry_run=dry_run)
                ordered_results[idx] = res
                if fail_fast and res.status == "error":
                    break
        else:
            with ThreadPoolExecutor(
                max_workers=min(max_workers, len(self.jobs))
            ) as pool:
                future_to_idx = {
                    pool.submit(_execute_isolated_job, job, force_dry_run=dry_run): idx
                    for idx, job in enumerate(self.jobs)
                }
                for fut in as_completed(future_to_idx):
                    idx = future_to_idx[fut]
                    ordered_results[idx] = fut.result()

        final_results = tuple(r for r in ordered_results if r is not None)
        succeeded = sum(1 for r in final_results if r.status in ("ok", "dry_run"))
        failed = sum(1 for r in final_results if r.status == "error")
        return RenderQueueSummary(
            total=len(self.jobs),
            succeeded=succeeded,
            failed=failed,
            dry_run=dry_run,
            results=final_results,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "jobs": [
                {
                    k: (str(v) if isinstance(v, Path) else v)
                    for k, v in asdict(j).items()
                    if v is not None
                }
                for j in self.jobs
            ]
        }


__all__ = [
    "RenderJob",
    "RenderJobResult",
    "RenderQueue",
    "RenderQueueSummary",
]
