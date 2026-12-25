#!/usr/bin/env python3
"""Verify pinned SHA-256 checksums for all registered vibewhl assets.

Usage:
    # Fast offline check (CI): verify all registered entries use HTTPS and pin 64-char sha256 digests
    uv run python scripts/verify_asset_checksums.py

    # Stream-verify specific or all assets against live upstream URLs
    uv run python scripts/verify_asset_checksums.py --check-remote --asset sf2:generaluser-gs
    uv run python scripts/verify_asset_checksums.py --check-remote
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import re
import sys
import time

import httpx

from vibewhl.assets import (
    _REDIRECT_STATUS_CODES,
    DEFAULT_USER_AGENT,
    IR_REGISTRY,
    MAX_REDIRECTS,
    PRESET_PACK_REGISTRY,
    SFZ_BANK_REGISTRY,
    SOUNDFONT_REGISTRY,
    AssetSpec,
    _validate_https_url,
)

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _all_assets() -> list[tuple[str, str, AssetSpec]]:
    items: list[tuple[str, str, AssetSpec]] = []
    for kind, registry in (
        ("sf2", SOUNDFONT_REGISTRY),
        ("sfz", SFZ_BANK_REGISTRY),
        ("ir", IR_REGISTRY),
        ("preset-pack", PRESET_PACK_REGISTRY),
    ):
        for name, spec in registry.items():
            items.append((kind, name, spec))
    return items


def _stream_sha256(
    url: str, *, timeout: float = 180.0, max_retries: int = 3
) -> tuple[str, int]:
    _validate_https_url(url)
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            current_url = url
            with httpx.Client(
                follow_redirects=False,
                timeout=httpx.Timeout(30.0, read=timeout),
            ) as client:
                for hop in range(MAX_REDIRECTS + 1):
                    _validate_https_url(current_url)
                    with client.stream(
                        "GET",
                        current_url,
                        headers={"User-Agent": DEFAULT_USER_AGENT},
                        follow_redirects=False,
                    ) as resp:
                        if resp.status_code in _REDIRECT_STATUS_CODES:
                            location = resp.headers.get("location")
                            if not location:
                                raise RuntimeError(
                                    f"Redirect ({resp.status_code}) from {current_url} missing Location header"
                                )
                            next_url = str(resp.url.join(location))
                            _validate_https_url(next_url)
                            if hop >= MAX_REDIRECTS:
                                raise RuntimeError(
                                    f"Too many redirects (>{MAX_REDIRECTS}) for {url}"
                                )
                            current_url = next_url
                            continue
                        resp.raise_for_status()
                        hasher = hashlib.sha256()
                        total = 0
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


def verify_registry_offline(assets: list[tuple[str, str, AssetSpec]]) -> list[str]:
    """Verify every registered asset uses HTTPS and has a valid 64-char SHA-256 pin."""
    errors: list[str] = []
    for kind, name, spec in assets:
        key = f"{kind}:{name}"
        try:
            _validate_https_url(spec.url)
        except ValueError as exc:
            errors.append(f"{key}: {exc}")
        for mirror in spec.mirrors:
            try:
                _validate_https_url(mirror)
            except ValueError as exc:
                errors.append(f"{key}: mirror {exc}")
        if not isinstance(spec.sha256, str) or not SHA256_RE.fullmatch(
            spec.sha256.lower()
        ):
            errors.append(f"{key}: invalid or missing sha256 pin ({spec.sha256!r})")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-remote",
        action="store_true",
        help="Stream each asset from its upstream HTTPS URL and verify its SHA-256 digest.",
    )
    parser.add_argument(
        "--asset",
        action="append",
        default=[],
        help="Filter to specific asset key(s), e.g. sf2:generaluser-gs.",
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="Parallel workers for remote checks."
    )
    args = parser.parse_args(argv)

    assets = _all_assets()
    if args.asset:
        wanted = set(args.asset)
        assets = [a for a in assets if f"{a[0]}:{a[1]}" in wanted]
        if not assets:
            print(
                f"No matching assets for: {', '.join(sorted(wanted))}", file=sys.stderr
            )
            return 2

    errors = verify_registry_offline(assets)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(f"Offline verification passed for {len(assets)} registered assets.")

    if not args.check_remote:
        return 0

    def _verify_one(item: tuple[str, str, AssetSpec]) -> tuple[str, str | None]:
        kind, name, spec = item
        key = f"{kind}:{name}"
        try:
            digest, size = _stream_sha256(spec.url)
        except Exception as exc:  # noqa: BLE001
            return key, f"download failed: {exc}"
        if digest != spec.sha256.lower():
            return key, f"sha256 mismatch: expected {spec.sha256.lower()}, got {digest}"
        if size < spec.min_bytes:
            return key, f"size {size} < min_bytes {spec.min_bytes}"
        return key, None

    remote_errors: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, args.workers)
    ) as pool:
        for key, remote_err in pool.map(_verify_one, assets):
            if remote_err:
                print(f"FAIL {key}: {remote_err}", file=sys.stderr)
                remote_errors.append(f"{key}: {remote_err}")
            else:
                print(f"OK   {key}")

    return 1 if remote_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
