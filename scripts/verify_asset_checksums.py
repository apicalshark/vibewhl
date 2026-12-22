#!/usr/bin/env python3
"""Verify or refresh pinned SHA-256 checksums for all registered vibewhl assets.

Usage:
    # Fast offline check (CI): verify all 78 entries use HTTPS and pin 64-char sha256 digests
    uv run python scripts/verify_asset_checksums.py

    # Stream-verify specific or all assets against live upstream URLs
    uv run python scripts/verify_asset_checksums.py --check-remote --asset sf2:generaluser-gs
    uv run python scripts/verify_asset_checksums.py --check-remote

    # Recompute and update src/vibewhl/data/asset_checksums.json
    uv run python scripts/verify_asset_checksums.py --update
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import sys
import time

import httpx

from vibewhl.assets import (
    ASSET_CHECKSUMS_PATH,
    DEFAULT_USER_AGENT,
    IR_REGISTRY,
    SFZ_BANK_REGISTRY,
    SOUNDFONT_REGISTRY,
    AssetSpec,
)

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _all_assets() -> list[tuple[str, str, AssetSpec]]:
    items: list[tuple[str, str, AssetSpec]] = []
    for kind, registry in (
        ("sf2", SOUNDFONT_REGISTRY),
        ("sfz", SFZ_BANK_REGISTRY),
        ("ir", IR_REGISTRY),
    ):
        for name, spec in registry.items():
            items.append((kind, name, spec))
    return items


def _stream_sha256(url: str, *, timeout: float = 180.0, max_retries: int = 3) -> tuple[str, int]:
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            hasher = hashlib.sha256()
            total = 0
            with httpx.stream(
                "GET",
                url,
                headers={"User-Agent": DEFAULT_USER_AGENT},
                follow_redirects=True,
                timeout=httpx.Timeout(30.0, read=timeout),
            ) as resp:
                resp.raise_for_status()
                if resp.url.scheme.lower() != "https":
                    raise RuntimeError(f"Non-HTTPS redirect target: {resp.url}")
                for chunk in resp.iter_bytes(chunk_size=262144):
                    if chunk:
                        hasher.update(chunk)
                        total += len(chunk)
            return hasher.hexdigest(), total
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < max_retries:
                time.sleep(2**attempt)
    assert last_exc is not None
    raise last_exc


def verify_manifest_offline(assets: list[tuple[str, str, AssetSpec]]) -> list[str]:
    errors: list[str] = []
    if not ASSET_CHECKSUMS_PATH.exists():
        errors.append(f"Missing checksum manifest: {ASSET_CHECKSUMS_PATH}")
        return errors

    payload = json.loads(ASSET_CHECKSUMS_PATH.read_text(encoding="utf-8"))
    manifest_assets = payload.get("assets", {}) if isinstance(payload, dict) else {}

    expected_keys = {f"{kind}:{name}" for kind, name, _ in assets}
    extra_keys = sorted(set(manifest_assets) - expected_keys)
    if extra_keys:
        errors.append(f"Manifest contains unknown asset keys: {', '.join(extra_keys)}")

    for kind, name, spec in assets:
        key = f"{kind}:{name}"
        if not spec.url.startswith("https://"):
            errors.append(f"{key}: URL does not use https:// ({spec.url})")
        for mirror in spec.mirrors:
            if not mirror.startswith("https://"):
                errors.append(f"{key}: mirror does not use https:// ({mirror})")
        if not spec.sha256 or not SHA256_RE.match(spec.sha256):
            errors.append(f"{key}: missing or invalid sha256 ({spec.sha256!r})")
        record = manifest_assets.get(key)
        if not isinstance(record, dict):
            errors.append(f"{key}: missing entry in {ASSET_CHECKSUMS_PATH.name}")
        elif record.get("sha256") != spec.sha256:
            errors.append(
                f"{key}: manifest sha256 ({record.get('sha256')!r}) != registry sha256 ({spec.sha256!r})"
            )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify or update pinned vibewhl asset SHA-256 checksums.")
    parser.add_argument(
        "--check-remote",
        action="store_true",
        help="Stream registered assets from upstream HTTPS URLs and verify their SHA-256 digests.",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Stream registered assets and update src/vibewhl/data/asset_checksums.json.",
    )
    parser.add_argument(
        "--asset",
        action="append",
        default=[],
        help="Optional asset key filter (e.g. sf2:generaluser-gs, sfz:sso, ir:openair-york-minster). Repeatable.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Maximum concurrent streams for --check-remote / --update (default: 6).",
    )
    args = parser.parse_args(argv)

    all_assets = _all_assets()
    if not args.update:
        errors = verify_manifest_offline(all_assets)
        if errors:
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
            return 1
        print(f"Offline manifest check passed: {len(all_assets)} assets verified.")
        if not args.check_remote:
            return 0

    selected = all_assets
    if args.asset:
        wanted = set(args.asset)
        selected = [item for item in all_assets if f"{item[0]}:{item[1]}" in wanted]
        found = {f"{k}:{n}" for k, n, _ in selected}
        missing = sorted(wanted - found)
        if missing:
            print(f"ERROR: Unknown asset key(s): {', '.join(missing)}", file=sys.stderr)
            return 2

    manifest_data: dict[str, object] = {"schema_version": 1, "assets": {}}
    if ASSET_CHECKSUMS_PATH.exists():
        loaded = json.loads(ASSET_CHECKSUMS_PATH.read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and isinstance(loaded.get("assets"), dict):
            manifest_data = loaded

    manifest_assets = dict(manifest_data["assets"])  # type: ignore[arg-type]
    failures: list[str] = []

    def _worker(item: tuple[str, str, AssetSpec]) -> tuple[str, AssetSpec, str | None, int, str | None]:
        kind, name, spec = item
        key = f"{kind}:{name}"
        try:
            digest, size = _stream_sha256(spec.url)
            return key, spec, digest, size, None
        except Exception as exc:  # noqa: BLE001
            return key, spec, None, 0, f"{type(exc).__name__}: {exc}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for key, spec, digest, size, err in pool.map(_worker, selected):
            if err is not None or digest is None:
                msg = f"{key}: download failed ({err})"
                print(f"FAIL {msg}", file=sys.stderr)
                failures.append(msg)
                continue
            if size < spec.min_bytes:
                msg = f"{key}: size {size} < min_bytes {spec.min_bytes}"
                print(f"FAIL {msg}", file=sys.stderr)
                failures.append(msg)
                continue
            if args.update:
                manifest_assets[key] = {
                    "version": spec.version,
                    "url": spec.url,
                    "bytes": size,
                    "sha256": digest,
                }
                print(f"UPDATED {key:36s} {size / 1e6:7.2f} MB  {digest}")
            elif spec.sha256 != digest:
                msg = f"{key}: expected {spec.sha256}, got {digest}"
                print(f"MISMATCH {msg}", file=sys.stderr)
                failures.append(msg)
            else:
                print(f"OK      {key:36s} {size / 1e6:7.2f} MB  {digest[:12]}...")

    if args.update:
        ASSET_CHECKSUMS_PATH.parent.mkdir(parents=True, exist_ok=True)
        out_payload = {
            "schema_version": 1,
            "assets": dict(sorted(manifest_assets.items())),
        }
        ASSET_CHECKSUMS_PATH.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {len(manifest_assets)} checksums to {ASSET_CHECKSUMS_PATH}")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
