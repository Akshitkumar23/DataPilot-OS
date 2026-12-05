"""Typed, fail-closed command execution contract."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, Mapping, Sequence

from backend.agent.security import SecurityContainmentError, resolve_canonical_path

EffectClass = Literal["reversible", "compensatable", "non_reversible"]


class CommandManifestError(ValueError):
    pass


def _canonical(path: str, *, must_exist: bool = False) -> str:
    if not path or "\x00" in path:
        raise CommandManifestError("Path cannot be empty or contain NUL bytes.")
    raw = str(path)
    if raw.startswith(("\\\\", "//", "\\\\?\\", "\\\\.\\")):
        raise CommandManifestError("UNC and device paths are not allowed in command manifests.")
    if os.name == "nt" and ":" in Path(raw).name:
        raise CommandManifestError("Alternate data streams are not allowed.")
    if must_exist and not os.path.exists(raw):
        raise CommandManifestError(f"Required path does not exist: {raw}")
    try:
        return resolve_canonical_path(raw)
    except SecurityContainmentError as exc:
        raise CommandManifestError(exc.message) from exc


def executable_digest(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class CommandLimits:
    timeout_seconds: int = 30
    memory_limit_bytes: int = 512 * 1024 * 1024
    cpu_time_seconds: int = 30
    max_processes: int = 8

    def validate(self) -> None:
        if not 1 <= self.timeout_seconds <= 3600:
            raise CommandManifestError("timeout_seconds must be between 1 and 3600.")
        if self.memory_limit_bytes < 32 * 1024 * 1024:
            raise CommandManifestError("memory_limit_bytes is below the safe minimum.")
        if not 1 <= self.cpu_time_seconds <= 3600 or not 1 <= self.max_processes <= 64:
            raise CommandManifestError("CPU and process limits are outside supported bounds.")


@dataclass(frozen=True)
class CommandManifest:
    executable: str
    argv: tuple[str, ...]
    cwd: str
    read_paths: tuple[str, ...] = ()
    write_paths: tuple[str, ...] = ()
    declared_outputs: tuple[str, ...] = ()
    executable_sha256: str | None = None
    network: Literal["none", "brokered"] = "none"
    allowed_domains: tuple[str, ...] = ()
    env: Mapping[str, str] = field(default_factory=dict)
    stdin_mode: Literal["closed", "text"] = "closed"
    limits: CommandLimits = field(default_factory=CommandLimits)
    effect_class: EffectClass = "non_reversible"
    compensation_id: str | None = None

    @classmethod
    def create(
        cls,
        *,
        executable: str,
        argv: Sequence[str],
        cwd: str,
        read_paths: Sequence[str] = (),
        write_paths: Sequence[str] = (),
        declared_outputs: Sequence[str] = (),
        **kwargs: object,
    ) -> "CommandManifest":
        resolved_executable = _canonical(executable, must_exist=True)
        if not kwargs.get("executable_sha256"):
            kwargs["executable_sha256"] = executable_digest(resolved_executable)
        manifest = cls(
            executable=resolved_executable,
            argv=tuple(str(item) for item in argv),
            cwd=_canonical(cwd, must_exist=True),
            read_paths=tuple(_canonical(item) for item in read_paths),
            write_paths=tuple(_canonical(item) for item in write_paths),
            declared_outputs=tuple(_canonical(item) for item in declared_outputs),
            **kwargs,
        )
        manifest.validate()
        return manifest

    def validate(self) -> None:
        if not os.path.isfile(self.executable):
            raise CommandManifestError("Executable must resolve to an existing file.")
        if not self.executable_sha256 or len(self.executable_sha256) != 64:
            raise CommandManifestError("Executable SHA-256 identity is required.")
        if executable_digest(self.executable) != self.executable_sha256.lower():
            raise CommandManifestError("Executable bytes changed after the manifest was approved.")
        if any("\x00" in value for value in self.argv):
            raise CommandManifestError("Arguments cannot contain NUL bytes.")
        if self.argv and os.path.normcase(self.argv[0]) != os.path.normcase(self.executable):
            raise CommandManifestError("argv[0] must be the resolved executable.")
        self.limits.validate()
        if self.network == "none" and self.allowed_domains:
            raise CommandManifestError("Domains cannot be granted when network is disabled.")
        if self.network == "brokered" and not self.allowed_domains:
            raise CommandManifestError("Brokered network requires an explicit domain allowlist.")
        if self.effect_class == "compensatable" and not self.compensation_id:
            raise CommandManifestError("Compensatable commands require a compensation id.")
        allowed_env = {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATHEXT"}
        if any(key.upper() not in allowed_env for key in self.env):
            raise CommandManifestError("Manifest environment contains a non-allowlisted variable.")

    @property
    def manifest_hash(self) -> str:
        payload = asdict(self)
        payload["env"] = dict(sorted(self.env.items()))
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def sanitized_env(self) -> dict[str, str]:
        return {str(key): str(value) for key, value in self.env.items()}


__all__ = [
    "CommandLimits", "CommandManifest", "CommandManifestError", "executable_digest",
]
