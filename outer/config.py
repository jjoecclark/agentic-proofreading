"""Load config.yaml, resolve paths, and check the pinned operations CSV (PLAN.md Sections 3.1, 10).

Run profiles (user, 2026-11-29): ``OUTER_RUN=<name>`` (or ``load_config(run=...)``) merges
``run_profiles.<name>`` from config.yaml over the rest. A profile's ``run`` block gives the run its own
harness, run and feedback folders, its own prompts folder, a ledger owner prefix (so per-session caps
and ``budget_usd.total`` count only that run's spend), and the task kinds it evaluates. Without a
profile the run is ``main`` with the original folders and every task kind.
"""

from __future__ import annotations

import hashlib
import os
import secrets
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"
RUN_ENV = "OUTER_RUN"
RUN_DEFAULTS: dict[str, Any] = {"name": "main", "harnesses_dir": "harnesses", "runs_dir": "runs",
                                "feedback_dir": "feedback", "prompts_dir": "outer/prompts", "owner_prefix": "",
                                "kinds": None}


class Config(dict):
    """config.yaml as a dict, plus helpers. ``cfg.path("world.socket")`` resolves a path setting."""

    root: Path

    def get_key(self, dotted: str) -> Any:
        node: Any = self
        for part in dotted.split("."):
            node = node[part]
        return node

    def path(self, dotted: str) -> Path:
        return resolve_path(self.get_key(dotted), self.root)

    @property
    def run(self) -> dict[str, Any]:
        return {**RUN_DEFAULTS, **(self.get("run") or {})}

    @property
    def run_name(self) -> str:
        return str(self.run["name"])

    @property
    def harnesses_dir(self) -> Path:
        return resolve_path(self.run["harnesses_dir"], self.root)

    @property
    def runs_dir(self) -> Path:
        return resolve_path(self.run["runs_dir"], self.root)

    @property
    def feedback_dir(self) -> Path:
        return resolve_path(self.run["feedback_dir"], self.root)

    @property
    def owner_prefix(self) -> str:
        """Prefix of every ledger owner (and proxy group) in this run; "" for the main run."""
        return str(self.run["owner_prefix"] or "")

    @property
    def kinds(self) -> list[str] | None:
        """Task kinds this run evaluates (merge, split, no_merge, no_split); None = all."""
        k = self.run["kinds"]
        return list(k) if k else None

    def prompt(self, name: str) -> Path:
        """outer/prompts/<name>, or the run's own copy when its prompts folder has one (code-relative)."""
        p = resolve_path(self.run["prompts_dir"], ROOT) / name
        return p if p.exists() else ROOT / "outer" / "prompts" / name


def resolve_path(value: str | os.PathLike, root: Path = ROOT) -> Path:
    p = Path(os.path.expanduser(str(value)))
    return p if p.is_absolute() else (root / p)


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: Path | None = None, check_data: bool = True, run: str | None = None) -> Config:
    path = Path(path) if path else CONFIG_PATH
    with open(path) as f:
        doc = yaml.safe_load(f)
    run = run or os.environ.get(RUN_ENV) or None
    profiles = doc.pop("run_profiles", None) or {}
    if run and run != "main":
        if run not in profiles:
            raise SystemExit(f"{RUN_ENV}={run}: no such run profile in {path} (have: {sorted(profiles)})")
        doc = _merge(doc, profiles[run])
        doc.setdefault("run", {})["name"] = run
    cfg = Config(doc)
    cfg.root = path.resolve().parent
    if check_data:
        check_operations_csv(cfg)
    return cfg


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_operations_csv(cfg: Config) -> None:
    """The CSV must be the pinned copy (sha256 prefix in config.yaml)."""
    csv = cfg.path("data.operations_csv")
    if not csv.exists():
        raise SystemExit(f"{csv} is missing; copy it from {cfg['data']['source_repo']} at commit "
                         f"{cfg['data']['source_commit']}")
    digest = sha256_file(csv)
    if not digest.startswith(cfg["data"]["sha256_prefix"]):
        raise SystemExit(f"{csv}: sha256 {digest[:16]} does not match the pinned prefix "
                         f"{cfg['data']['sha256_prefix']}")


def token_secret(cfg: Config, create: bool = True) -> bytes:
    """The HMAC key that signs world session tokens and proxy run tokens. Lives outside the
    repository (never bound into a container); created on first use with mode 600."""
    path = cfg.path("secrets.token_secret_file")
    if not path.exists():
        if not create:
            raise SystemExit(f"token secret {path} is missing")
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_hex(32))
    return path.read_text().strip().encode()
