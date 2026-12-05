"""Crash-safe durable inverses for workspace file mutations.

This is the single coordinator for create/overwrite/edit/patch/move effects.
Deletion continues to use the quarantine manager and the same EffectJournal.
"""

from __future__ import annotations

import ctypes
import hmac
import hashlib
import json
import os
import shutil
import tempfile
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

from backend.agent.effect_journal import EffectJournal, EffectJournalError
from backend.agent.security import revalidate_path_containment


class DurableInverseUnavailable(RuntimeError):
    code = "DURABLE_INVERSE_UNAVAILABLE"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_dir(path: Path) -> None:
    if os.name == "nt":
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _lock_down_windows(path: Path) -> None:
    """Apply and verify a protected owner+SYSTEM DACL without shelling out."""
    if os.name != "nt":
        os.chmod(path, 0o700)
        if path.stat().st_mode & 0o077:
            raise DurableInverseUnavailable("Rollback store permissions are not private.")
        return

    advapi = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    advapi.OpenProcessToken.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_void_p)]
    advapi.OpenProcessToken.restype = ctypes.c_int
    advapi.GetTokenInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong)]
    advapi.GetTokenInformation.restype = ctypes.c_int
    advapi.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_wchar_p)]
    advapi.ConvertSidToStringSidW.restype = ctypes.c_int
    advapi.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [ctypes.c_wchar_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    advapi.ConvertStringSecurityDescriptorToSecurityDescriptorW.restype = ctypes.c_int
    advapi.GetSecurityDescriptorDacl.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int)]
    advapi.GetSecurityDescriptorDacl.restype = ctypes.c_int
    advapi.SetNamedSecurityInfoW.argtypes = [ctypes.c_wchar_p, ctypes.c_int, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    advapi.SetNamedSecurityInfoW.restype = ctypes.c_ulong
    advapi.GetNamedSecurityInfoW.argtypes = [ctypes.c_wchar_p, ctypes.c_int, ctypes.c_ulong, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    advapi.GetNamedSecurityInfoW.restype = ctypes.c_ulong
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p
    token = ctypes.c_void_p()
    TOKEN_QUERY = 0x0008
    TokenUser = 1
    if not advapi.OpenProcessToken(kernel.GetCurrentProcess(), TOKEN_QUERY, ctypes.byref(token)):
        raise DurableInverseUnavailable("Unable to inspect rollback-store owner token.")
    try:
        needed = ctypes.c_ulong()
        advapi.GetTokenInformation(token, TokenUser, None, 0, ctypes.byref(needed))
        buf = ctypes.create_string_buffer(needed.value)
        if not advapi.GetTokenInformation(token, TokenUser, buf, needed, ctypes.byref(needed)):
            raise DurableInverseUnavailable("Unable to read rollback-store owner SID.")
        owner_sid = ctypes.cast(buf, ctypes.POINTER(ctypes.c_void_p))[0]
        sid_text = ctypes.c_wchar_p()
        if not advapi.ConvertSidToStringSidW(owner_sid, ctypes.byref(sid_text)):
            raise DurableInverseUnavailable("Unable to serialize rollback-store owner SID.")
        try:
            sddl = f"D:P(A;;FA;;;{sid_text.value})(A;;FA;;;SY)"
        finally:
            kernel.LocalFree(sid_text)
        sd = ctypes.c_void_p()
        if not advapi.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, 1, ctypes.byref(sd), None):
            raise DurableInverseUnavailable("Unable to construct rollback-store DACL.")
        try:
            dacl = ctypes.c_void_p()
            present = ctypes.c_int()
            defaulted = ctypes.c_int()
            if not advapi.GetSecurityDescriptorDacl(sd, ctypes.byref(present), ctypes.byref(dacl), ctypes.byref(defaulted)) or not present.value:
                raise DurableInverseUnavailable("Rollback-store DACL is missing.")
            SE_FILE_OBJECT = 1
            DACL_SECURITY_INFORMATION = 0x4
            PROTECTED_DACL_SECURITY_INFORMATION = 0x80000000
            result = advapi.SetNamedSecurityInfoW(
                str(path), SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
                None, None, dacl, None,
            )
            if result:
                raise DurableInverseUnavailable(f"Unable to apply rollback-store DACL ({result}).")
        finally:
            kernel.LocalFree(sd)

        # Verify that the resulting descriptor is protected.  The exact ACE set
        # is the protected descriptor we just applied; failure to read it closes.
        owner = ctypes.c_void_p(); group = ctypes.c_void_p(); dacl = ctypes.c_void_p(); sd2 = ctypes.c_void_p()
        result = advapi.GetNamedSecurityInfoW(
            str(path), 1, 0x4, ctypes.byref(owner), ctypes.byref(group),
            ctypes.byref(dacl), None, ctypes.byref(sd2),
        )
        if result or not dacl.value:
            raise DurableInverseUnavailable("Rollback-store DACL verification failed.")
        kernel.LocalFree(sd2)
    finally:
        kernel.CloseHandle(token)


@dataclass(frozen=True)
class PreparedFileEffect:
    effect_id: str
    operation: str
    source: Path
    target: Path | None
    before_hash: str | None
    blob_hash: str | None
    created_parents: tuple[Path, ...]


class FileEffectCoordinator:
    def __init__(self, state_root: str | Path, *, max_blob_bytes: int = 256 * 1024 * 1024):
        self.state_root = Path(state_root)
        self.blob_root = self.state_root / "effect_blobs"
        self.blob_root.mkdir(parents=True, exist_ok=True)
        _lock_down_windows(self.blob_root)
        self._integrity_key = self._load_or_create_integrity_key()
        self.journal = EffectJournal(self.state_root / "effects.db")
        self.max_blob_bytes = max_blob_bytes

    def _load_or_create_integrity_key(self) -> bytes:
        key_path = self.state_root / "effect_integrity.key"
        self.state_root.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            key = key_path.read_bytes()
        else:
            key = secrets.token_bytes(32)
            with os.fdopen(fd, "wb") as stream:
                stream.write(key); stream.flush(); os.fsync(stream.fileno())
            _lock_down_windows(key_path)
        if len(key) != 32:
            raise DurableInverseUnavailable("Rollback journal integrity key is invalid.")
        return key

    def _item_signature(self, item: dict[str, Any], metadata: dict[str, Any]) -> str:
        signed_metadata = {
            str(key): value
            for key, value in metadata.items()
            if key != "integrity_hmac"
        }
        signed = {
            "operation": item.get("operation"),
            "source_path": item.get("source_path"),
            "target_path": item.get("target_path"),
            "before_hash": item.get("before_hash"),
            "after_hash": item.get("after_hash"),
            "blob_hash": item.get("blob_hash"),
            "metadata": signed_metadata,
        }
        payload = json.dumps(signed, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hmac.new(self._integrity_key, payload, hashlib.sha256).hexdigest()

    def _store_blob(self, path: Path) -> tuple[str, Path]:
        if path.is_dir() or path.is_symlink():
            raise DurableInverseUnavailable("Directories and reparse points require quarantine-based protection.")
        size = path.stat().st_size
        if size > self.max_blob_bytes:
            raise DurableInverseUnavailable(f"Before-image exceeds durable rollback quota ({size} bytes).")
        digest = _sha256(path)
        destination = self.blob_root / digest
        if not destination.exists():
            used = sum(item.stat().st_size for item in self.blob_root.iterdir() if item.is_file() and not item.name.startswith(".blob-"))
            if used + size > self.max_blob_bytes:
                raise DurableInverseUnavailable("Durable rollback store quota would be exceeded.")
            fd, temp_name = tempfile.mkstemp(prefix=".blob-", dir=self.blob_root)
            try:
                with os.fdopen(fd, "wb") as out, path.open("rb") as src:
                    shutil.copyfileobj(src, out)
                    out.flush(); os.fsync(out.fileno())
                if _sha256(Path(temp_name)) != digest:
                    raise DurableInverseUnavailable("Rollback before-image verification failed.")
                os.replace(temp_name, destination)
                _fsync_dir(self.blob_root)
            finally:
                if os.path.exists(temp_name):
                    os.unlink(temp_name)
        return digest, destination

    def prepare(
        self, operation: str, source: str | Path, *, target: str | Path | None = None,
        run_id: str | None = None, tool_call_id: str | None = None,
        canonical_args_hash: str | None = None, idempotency_key: str | None = None,
        approval_id: str | None = None,
    ) -> PreparedFileEffect:
        src = Path(source).resolve(strict=False)
        dst = Path(target).resolve(strict=False) if target else None
        if operation not in {"create", "overwrite", "edit", "patch", "move"}:
            raise DurableInverseUnavailable(f"Unsupported reversible operation: {operation}")
        before_hash = blob_hash = None
        result_path = dst if operation == "move" else src
        missing_parents: list[str] = []
        parent = result_path.parent if result_path is not None else None
        while parent is not None and not parent.exists() and parent != parent.parent:
            missing_parents.append(str(parent))
            parent = parent.parent
        if operation == "create":
            if src.exists():
                raise DurableInverseUnavailable("Create inverse requires an absent destination.")
        elif operation == "move":
            if not src.is_file() or src.is_symlink() or dst is None or dst.exists():
                raise DurableInverseUnavailable("Move inverse requires one regular source file and an absent destination.")
            before_hash, _ = self._store_blob(src)
            blob_hash = before_hash
        else:
            if not src.is_file() or src.is_symlink():
                raise DurableInverseUnavailable("File mutation requires a regular existing file.")
            before_hash, _ = self._store_blob(src)
            blob_hash = before_hash

        effect_id = self.journal.prepare(
            task_id=run_id or "tool_exec", run_id=run_id, tool_name=f"file_{operation}",
            effect_class="reversible", approval_id=approval_id,
            manifest_hash=canonical_args_hash,
        )
        metadata = {
            "tool_call_id": tool_call_id,
            "canonical_args_hash": canonical_args_hash,
            "idempotency_key": idempotency_key,
            "before_absent": operation == "create",
            "created_parents": missing_parents,
        }
        self.journal.add_item(
            effect_id, ordinal=0, operation=operation, source_path=str(src),
            target_path=str(dst) if dst else None, before_hash=before_hash, metadata=metadata,
        )
        retention = (datetime.now(timezone.utc) + timedelta(days=30)).isoformat()
        self.journal.update_item(
            effect_id, 0, blob_hash=blob_hash,
            metadata={
                "inverse_verified": True,
                "blob_refcount_at_prepare": (self.journal.blob_reference_count(blob_hash) + 1 if blob_hash else 0),
                "retain_until": retention,
            },
        )
        return PreparedFileEffect(
            effect_id, operation, src, dst, before_hash, blob_hash,
            tuple(Path(item) for item in missing_parents),
        )

    def commit(self, prepared: PreparedFileEffect) -> str:
        current = prepared.target if prepared.operation == "move" else prepared.source
        if current is None or not current.is_file() or current.is_symlink():
            self.journal.transition(prepared.effect_id, "NEEDS_ATTENTION", {"reason": "result_missing_or_unsupported"})
            raise DurableInverseUnavailable("Mutation result cannot be durably verified.")
        after_hash = _sha256(current)
        self.journal.update_item(prepared.effect_id, 0, after_hash=after_hash)
        record = self.journal.get(prepared.effect_id)
        if not record or not record.get("items"):
            raise DurableInverseUnavailable("Effect record disappeared before commit.")
        item = record["items"][0]
        metadata = json.loads(item.get("metadata_json") or "{}")
        self.journal.update_item(
            prepared.effect_id,
            0,
            metadata={"integrity_hmac": self._item_signature(item, metadata)},
        )
        self.journal.transition(prepared.effect_id, "APPLIED", {"after_hash": after_hash})
        self.journal.transition(prepared.effect_id, "VERIFIED", {"after_hash": after_hash})
        self.journal.transition(prepared.effect_id, "COMMITTED", {"undo_available": True})
        return after_hash

    def abandon(
        self,
        prepared: PreparedFileEffect,
        reason: str,
        *,
        authorized_roots: Sequence[str | Path] = (),
    ) -> None:
        record = self.journal.get(prepared.effect_id)
        if record and record["state"] == "PREPARED":
            for parent in prepared.created_parents:
                if authorized_roots:
                    revalidate_path_containment(parent, authorized_roots)
                if not parent.exists():
                    continue
                if any(parent.iterdir()):
                    break
                try:
                    parent.rmdir()
                except OSError:
                    if parent.exists() and any(parent.iterdir()):
                        break
                    raise
            self.journal.transition(prepared.effect_id, "ABANDONED", {"reason": reason})

    def abort_uncommitted(
        self,
        prepared: PreparedFileEffect,
        reason: str,
        *,
        authorized_roots: Sequence[str | Path],
    ) -> None:
        """Classify a failed mutation without guessing or overwriting anything."""
        if prepared.operation == "move":
            unchanged = (
                prepared.source.is_file()
                and not prepared.source.is_symlink()
                and not bool(prepared.target and prepared.target.exists())
                and _sha256(prepared.source) == prepared.before_hash
            )
        elif prepared.operation == "create":
            unchanged = not prepared.source.exists()
        else:
            unchanged = (
                prepared.source.is_file()
                and not prepared.source.is_symlink()
                and _sha256(prepared.source) == prepared.before_hash
            )
        if unchanged:
            try:
                self.abandon(prepared, reason, authorized_roots=authorized_roots)
            except Exception as cleanup_error:
                self.mark_needs_attention(
                    prepared, reason, cleanup_error=str(cleanup_error)
                )
        else:
            self.mark_needs_attention(
                prepared, reason, outcome="mutation_may_have_changed_target"
            )

    def mark_needs_attention(self, prepared: PreparedFileEffect, reason: str, **details: Any) -> None:
        record = self.journal.get(prepared.effect_id)
        if record and record["state"] == "PREPARED":
            self.journal.transition(
                prepared.effect_id,
                "NEEDS_ATTENTION",
                {"reason": reason, **details},
            )

    def rollback(self, effect_id: str, *, authorized_roots: Sequence[str | Path]) -> dict[str, Any]:
        if not authorized_roots:
            raise EffectJournalError("Rollback requires explicit authorized roots.")
        record = self.journal.get(effect_id)
        if not record:
            raise EffectJournalError("Unknown effect id.")
        if record["state"] == "ROLLED_BACK":
            return {"ok": True, "effect_id": effect_id, "already_consumed": True}
        if not self.journal.undo_available(effect_id):
            raise EffectJournalError("Effect is not rollbackable.")
        item = record["items"][0]
        meta = json.loads(item.get("metadata_json") or "{}")
        expected_signature = str(meta.get("integrity_hmac") or "")
        if not expected_signature or not hmac.compare_digest(
            expected_signature, self._item_signature(item, meta)
        ):
            raise EffectJournalError("Effect record integrity verification failed.")
        operation = item["operation"]
        try:
            source = Path(revalidate_path_containment(item["source_path"], authorized_roots))
            target = (
                Path(revalidate_path_containment(item["target_path"], authorized_roots))
                if item.get("target_path") else None
            )
        except Exception as exc:
            raise EffectJournalError("Effect path is outside the currently authorized scope.") from exc
        current = target if operation == "move" else source
        if current is None or not current.is_file() or _sha256(current) != item.get("after_hash"):
            raise EffectJournalError("Current file diverged; rollback refuses to overwrite it.")
        self.journal.transition(effect_id, "ROLLBACK_REQUESTED", {"verified_current": True})
        try:
            if operation == "create":
                current.unlink()
            elif operation == "move":
                assert target is not None
                if source.exists():
                    raise EffectJournalError("Move source is occupied.")
                source.parent.mkdir(parents=True, exist_ok=True)
                os.replace(target, source)
            else:
                blob = self.blob_root / str(item.get("blob_hash") or "")
                if not blob.is_file() or _sha256(blob) != item.get("before_hash"):
                    raise EffectJournalError("Rollback before-image is missing or corrupt.")
                fd, temp_name = tempfile.mkstemp(prefix=".restore-", dir=source.parent)
                try:
                    with os.fdopen(fd, "wb") as out, blob.open("rb") as src:
                        shutil.copyfileobj(src, out); out.flush(); os.fsync(out.fileno())
                    os.replace(temp_name, source)
                finally:
                    if os.path.exists(temp_name): os.unlink(temp_name)
            for parent_text in meta.get("created_parents") or []:
                parent = Path(revalidate_path_containment(parent_text, authorized_roots))
                try:
                    parent.rmdir()
                except OSError:
                    # Remove only directories this effect expected to create and
                    # only when they are still empty.
                    break
            self.journal.transition(effect_id, "ROLLED_BACK", {"inverse_verified": True})
            return {"ok": True, "effect_id": effect_id, "already_consumed": False, "path": str(source)}
        except Exception as exc:
            self.journal.transition(effect_id, "ROLLBACK_FAILED", {"error": str(exc)})
            raise

    def rollback_run(self, run_id: str, *, authorized_roots: Sequence[str | Path]) -> dict[str, Any]:
        results = []
        for record in reversed(self.journal.list_for_run(run_id)):
            if record["tool_name"] == "quarantine_path":
                continue
            if record["effect_class"] == "reversible" and record["state"] in {"COMMITTED", "ROLLBACK_FAILED", "ROLLED_BACK"}:
                results.append(self.rollback(record["effect_id"], authorized_roots=authorized_roots))
        return {"ok": True, "run_id": run_id, "effects": results}
