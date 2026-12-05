"""
DataPilot OS — Air-Gapped Node Licensing & Private Server Daemon.
Provides deterministic hardware fingerprinting, HMAC-SHA256 signature generation
and verification, tier enforcement, and offline license file persistence.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import platform
import time
import uuid
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field
from backend.agent.windows_native import run_trusted_helper

logger = logging.getLogger("datapilot.licensing")

DEFAULT_MASTER_KEY = "datapilot_sovereign_master_key_airgap_offline_2026"


class LicenseFormatError(ValueError):
    """Raised when license token or file format is corrupted, invalid, or malformed."""
    pass


class HardwareIdentityError(RuntimeError):
    """Raised when deterministic hardware identity cannot be established reliably."""
    pass


class LicenseTier(str, Enum):
    """Supported license tiers for DataPilot OS node deployments."""
    COMMUNITY = "COMMUNITY"
    ENTERPRISE_NODE = "ENTERPRISE_NODE"
    ENTERPRISE_CLUSTER = "ENTERPRISE_CLUSTER"


class LicensePayload(BaseModel):
    """Cryptographically signed payload defining node operational limits."""
    license_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    customer_id: str
    customer_name: str
    node_fingerprint: str
    tier: LicenseTier
    max_workers: int = Field(default=1, ge=1)
    issued_at: int = Field(default_factory=lambda: int(time.time()))
    expires_at: int
    features: List[str] = Field(default_factory=list)


class LicenseValidationResult(BaseModel):
    """Immutable result of a license cryptographic verification check."""
    valid: bool
    status: str
    tampered: bool = False
    reason: Optional[str] = None
    payload: Optional[LicensePayload] = None
    message: str

    def model_post_init(self, __context: Any) -> None:
        if self.reason is None:
            self.reason = self.status


class HardwareFingerprintGenerator:
    """
    Harvests deterministic local hardware identifiers with 100% offline isolation.
    Combines CPU ID, Motherboard/System UUID, and primary MAC address into a SHA-256 digest.
    Zero network calls, zero external telemetry.
    """
    _cached_fingerprint: Optional[str] = None
    _cached_components: Optional[Dict[str, str]] = None

    @classmethod
    def _get_persistent_identity_path(cls) -> Path:
        """Returns the configured or default path for the persistent node identity file."""
        env_val = os.getenv("DATAPILOT_NODE_IDENTITY_FILE")
        if env_val:
            return Path(env_val)
        return Path(".datapilot/node_identity")

    @classmethod
    def _get_or_create_persistent_node_identity(cls) -> str:
        """
        Retrieve or persist an immutable node identity token in .datapilot/node_identity.
        Ensures machine identity remains immutable even when hardware subsystem calls fail.
        """
        target_path = cls._get_persistent_identity_path()
        try:
            if target_path.exists() and target_path.is_file():
                content = target_path.read_text(encoding="utf-8").strip()
                if content:
                    return content

            # Generate new deterministic persistent node identifier
            target_path.parent.mkdir(parents=True, exist_ok=True)
            new_id = f"PERSISTENT-NODE-{uuid.uuid4()}"
            target_path.write_text(new_id, encoding="utf-8")
            try:
                os.chmod(target_path, 0o600)
            except Exception:
                pass
            return new_id
        except Exception as e:
            logger.warning("Failed to access persistent node identity file %s: %s", target_path, e)
            raise HardwareIdentityError(f"Cannot establish or persist node identity: {e}") from e

    @classmethod
    def _harvest_windows_registry(cls) -> Optional[str]:
        """
        Fast, direct registry reading via built-in winreg (<0.1 ms, zero subprocesses).
        Reads MachineGuid from HKEY_LOCAL_MACHINE\\SOFTWARE\\Microsoft\\Cryptography,
        and BaseBoardProduct / SystemManufacturer from HKEY_LOCAL_MACHINE\\HARDWARE\\DESCRIPTION\\System\\BIOS.
        """
        try:
            import winreg

            guid: Optional[str] = None
            try:
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography") as key:
                    val, _ = winreg.QueryValueEx(key, "MachineGuid")
                    if val and str(val).strip():
                        guid = str(val).strip()
            except Exception:
                pass

            extra: List[str] = []
            try:
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\BIOS") as bios_key:
                    try:
                        mfg, _ = winreg.QueryValueEx(bios_key, "SystemManufacturer")
                        if mfg and str(mfg).strip():
                            extra.append(str(mfg).strip())
                    except Exception:
                        pass
                    try:
                        prod, _ = winreg.QueryValueEx(bios_key, "BaseBoardProduct")
                        if prod and str(prod).strip():
                            extra.append(str(prod).strip())
                    except Exception:
                        pass
            except Exception:
                pass

            if guid:
                if extra:
                    return f"{guid}_{'_'.join(extra)}"
                return guid
            elif extra:
                return "_".join(extra)
        except Exception:
            pass
        return None

    @classmethod
    def _harvest_windows_cpu(cls) -> str:
        """Inspect CPU ID on Windows via direct registry read, PowerShell CIM, or fallback wmic."""
        # 1. Direct registry reading (<0.1ms, zero subprocesses)
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                val, _ = winreg.QueryValueEx(key, "Identifier")
                if val and str(val).strip():
                    return str(val).strip()
        except Exception:
            pass

        # 2. PowerShell CIM
        try:
            res = run_trusted_helper(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", "(Get-CimInstance Win32_Processor).ProcessorId"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip()
        except Exception:
            pass

        # 3. Fallback WMIC
        try:
            res = run_trusted_helper(
                ["wmic", "cpu", "get", "processorid"],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if res.returncode == 0:
                lines = [line.strip() for line in res.stdout.splitlines() if line.strip() and "processorid" not in line.lower()]
                if lines:
                    return lines[0]
        except Exception:
            pass

        return f"{platform.processor()}_{platform.machine()}".strip()

    @classmethod
    def _harvest_windows_uuid(cls) -> str:
        """
        Inspect Motherboard/System UUID on Windows.
        Prefers fast, direct registry reading (<0.1 ms, zero subprocesses).
        Falls back to PowerShell CIM (with adequate timeout), WMIC,
        or persistent node identity file.
        Never silently falls back to a transient volatile identity.
        """
        # 1. Direct Registry read (MachineGuid + BIOS details)
        reg_id = cls._harvest_windows_registry()
        if reg_id:
            return reg_id

        # 2. PowerShell CIM
        try:
            res = run_trusted_helper(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", "(Get-CimInstance Win32_ComputerSystemProduct).UUID"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip()
        except Exception:
            pass

        # 3. Fallback WMIC
        try:
            res = run_trusted_helper(
                ["wmic", "csproduct", "get", "uuid"],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if res.returncode == 0:
                lines = [line.strip() for line in res.stdout.splitlines() if line.strip() and "uuid" not in line.lower()]
                if lines:
                    return lines[0]
        except Exception:
            pass

        # 4. Reliable persistent node identity file in .datapilot/node_identity
        try:
            return cls._get_or_create_persistent_node_identity()
        except Exception:
            pass

        # 5. Stable platform node identifier
        node_name = platform.node()
        if node_name:
            return f"NODE_{node_name}"

        raise HardwareIdentityError("Unable to establish deterministic hardware identity on Windows host.")

    @classmethod
    def _harvest_linux_cpu(cls) -> str:
        """Inspect processor serial or model from /proc/cpuinfo on Linux."""
        try:
            if os.path.exists("/proc/cpuinfo"):
                with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        if "Serial" in line:
                            parts = line.split(":")
                            if len(parts) > 1 and parts[1].strip() not in ("0000000000000000", ""):
                                return parts[1].strip()
                        if "model name" in line:
                            parts = line.split(":")
                            if len(parts) > 1 and parts[1].strip():
                                return parts[1].strip()
        except Exception:
            pass

        return f"{platform.processor()}_{platform.machine()}".strip()

    @classmethod
    def _harvest_linux_uuid(cls) -> str:
        """Inspect system DMI UUID or machine-id on Linux."""
        try:
            if os.path.exists("/sys/class/dmi/id/product_uuid"):
                with open("/sys/class/dmi/id/product_uuid", "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read().strip()
                    if content:
                        return content
            if os.path.exists("/etc/machine-id"):
                with open("/etc/machine-id", "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read().strip()
                    if content:
                        return content
        except Exception:
            pass

        try:
            return cls._get_or_create_persistent_node_identity()
        except Exception:
            pass

        node_name = platform.node()
        if node_name:
            return f"NODE_{node_name}"

        return str(uuid.getnode())

    @classmethod
    def _harvest_darwin_cpu(cls) -> str:
        """Inspect CPU brand string on macOS via sysctl."""
        try:
            res = run_trusted_helper(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip()
        except Exception:
            pass

        return f"{platform.processor()}_{platform.machine()}".strip()

    @classmethod
    def _harvest_darwin_uuid(cls) -> str:
        """Inspect IOPlatformUUID on macOS via ioreg."""
        try:
            res = run_trusted_helper(
                ["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if res.returncode == 0:
                for line in res.stdout.splitlines():
                    if "IOPlatformUUID" in line:
                        parts = line.split("=")
                        if len(parts) > 1:
                            val = parts[1].strip().strip('"').strip()
                            if val:
                                return val
        except Exception:
            pass

        try:
            return cls._get_or_create_persistent_node_identity()
        except Exception:
            pass

        node_name = platform.node()
        if node_name:
            return f"NODE_{node_name}"

        return str(uuid.getnode())

    @classmethod
    def get_cpu_id(cls) -> str:
        """Harvest CPU component identification string based on host OS."""
        sys_name = platform.system()
        if sys_name == "Windows":
            return cls._harvest_windows_cpu()
        elif sys_name == "Linux":
            return cls._harvest_linux_cpu()
        elif sys_name == "Darwin":
            return cls._harvest_darwin_cpu()
        else:
            return f"{platform.processor()}_{platform.machine()}".strip()

    @classmethod
    def get_system_uuid(cls) -> str:
        """Harvest Motherboard/System UUID based on host OS."""
        sys_name = platform.system()
        if sys_name == "Windows":
            return cls._harvest_windows_uuid()
        elif sys_name == "Linux":
            return cls._harvest_linux_uuid()
        elif sys_name == "Darwin":
            return cls._harvest_darwin_uuid()
        else:
            return str(uuid.getnode())

    @classmethod
    def get_mac_address(cls) -> str:
        """Extract primary MAC address formatted as uppercase colon-separated hex."""
        mac_num = uuid.getnode()
        return ":".join(f"{(mac_num >> (8 * i)) & 0xFF:02X}" for i in reversed(range(6)))

    @classmethod
    def get_raw_components(cls, force_refresh: bool = False) -> Dict[str, str]:
        """Collect normalized hardware component dictionary."""
        if cls._cached_components is not None and not force_refresh:
            return dict(cls._cached_components)

        cpu = " ".join(cls.get_cpu_id().split()).strip()
        mb = " ".join(cls.get_system_uuid().split()).strip()
        mac = " ".join(cls.get_mac_address().split()).strip()
        comps = {"cpu": cpu, "mb": mb, "mac": mac}
        cls._cached_components = comps
        return comps

    @classmethod
    def get_hardware_fingerprint(cls, force_refresh: bool = False) -> str:
        """
        Compute canonical DPNODE SHA-256 fingerprint from hardware components.
        Returns a canonical string formatted as: DPNODE-<64-hex-digest>.
        Caches the result in memory for deterministic consistency unless force_refresh is True.
        """
        if cls._cached_fingerprint is not None and not force_refresh:
            return cls._cached_fingerprint

        components = cls.get_raw_components(force_refresh=force_refresh)
        canonical_raw = f"CPU:{components['cpu']}|MB:{components['mb']}|MAC:{components['mac']}"
        digest = hashlib.sha256(canonical_raw.encode("utf-8")).hexdigest()
        canonical_fp = f"DPNODE-{digest}"
        cls._cached_fingerprint = canonical_fp
        return canonical_fp

    @classmethod
    def clear_cache(cls) -> None:
        """Clear cached fingerprint and hardware components."""
        cls._cached_fingerprint = None
        cls._cached_components = None


def get_hardware_fingerprint(force_refresh: bool = False) -> str:
    """Convenience helper returning the host machine's canonical hardware fingerprint."""
    return HardwareFingerprintGenerator.get_hardware_fingerprint(force_refresh=force_refresh)


class NodeLicenseEngine:
    """
    Cryptographic license manager for DataPilot OS sovereign nodes.
    Issues and verifies HMAC-SHA256 tokens binding instances to hardware fingerprints,
    enforcing concurrency bounds, validity periods, and feature flags.
    """

    def __init__(self, master_key: Optional[str] = None):
        env_key = os.getenv("DATAPILOT_LICENSE_MASTER_KEY")
        self.master_key = (master_key or env_key or DEFAULT_MASTER_KEY).strip()

    def generate_license(
        self,
        customer_id: str,
        customer_name: str,
        node_fingerprint: str,
        tier: LicenseTier,
        max_workers: int,
        expires_at: int,
        features: Optional[List[str]] = None,
        issued_at: Optional[int] = None,
        secret_key: Optional[str] = None,
        license_id: Optional[str] = None,
    ) -> str:
        """
        Generate and cryptographically sign an offline HMAC-SHA256 license token.
        Token format: <base64_urlsafe_payload>.<hmac_sha256_hex>
        """
        key = (secret_key or self.master_key).strip()
        current_time = int(time.time())
        actual_issued_at = issued_at if issued_at is not None else current_time

        default_features = (
            ["intranet_daemon", "multi_client", "duckdb_streaming", "unlimited_pii_vault"]
            if tier != LicenseTier.COMMUNITY
            else ["desktop_eda", "local_models", "standard_export"]
        )
        assigned_features = features if features is not None else default_features

        payload = LicensePayload(
            license_id=license_id or str(uuid.uuid4()),
            customer_id=customer_id.strip(),
            customer_name=customer_name.strip(),
            node_fingerprint=node_fingerprint.strip(),
            tier=tier,
            max_workers=max_workers,
            issued_at=actual_issued_at,
            expires_at=expires_at,
            features=assigned_features,
        )

        canonical_json = json.dumps(payload.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        payload_b64 = base64.urlsafe_b64encode(canonical_json.encode("utf-8")).decode("utf-8").rstrip("=")
        signature = hmac.new(key.encode("utf-8"), payload_b64.encode("utf-8"), hashlib.sha256).hexdigest()

        return f"{payload_b64}.{signature}"

    def validate_license(
        self,
        token: str,
        current_fingerprint: Optional[str] = None,
        secret_key: Optional[str] = None,
    ) -> LicenseValidationResult:
        """
        Cryptographically validate an offline license token with constant-time HMAC comparison,
        clock tampering detection, expiration verification, and hardware binding checks.
        """
        if not isinstance(token, str) or not token.strip():
            return LicenseValidationResult(
                valid=False,
                status="MALFORMED_TOKEN",
                payload=None,
                message="License token is empty or invalid string",
            )

        token_str = token.strip()
        parts = token_str.split(".")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            return LicenseValidationResult(
                valid=False,
                status="MALFORMED_TOKEN",
                payload=None,
                message="License token format invalid: expected <base64_payload>.<signature>",
            )

        payload_b64, signature = parts[0], parts[1]

        # 1. Base64 payload decode
        try:
            padding = (4 - len(payload_b64) % 4) % 4
            raw_bytes = base64.urlsafe_b64decode(payload_b64 + ("=" * padding))
            raw_json = raw_bytes.decode("utf-8")
        except Exception as err:
            return LicenseValidationResult(
                valid=False,
                status="MALFORMED_TOKEN",
                payload=None,
                message=f"Failed to decode base64 license payload: {err}",
            )

        # 2. JSON schema validation
        try:
            data = json.loads(raw_json)
            payload = LicensePayload.model_validate(data)
        except Exception as err:
            return LicenseValidationResult(
                valid=False,
                status="MALFORMED_TOKEN",
                payload=None,
                message=f"License payload schema validation failed: {err}",
            )

        # 3. Cryptographic HMAC validation (constant time)
        key = (secret_key or self.master_key).strip()
        expected_sig = hmac.new(key.encode("utf-8"), payload_b64.encode("utf-8"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature, expected_sig):
            return LicenseValidationResult(
                valid=False,
                status="TAMPERED_SIGNATURE",
                tampered=True,
                reason="SIGNATURE_MISMATCH",
                payload=None,
                message="Cryptographic signature mismatch: license token has been altered or signed with an unauthorized key",
            )

        now = int(time.time())

        # 4. Clock tampering check (allow 300s clock drift)
        if now < (payload.issued_at - 300):
            return LicenseValidationResult(
                valid=False,
                status="INVALID_TIMESTAMP",
                tampered=True,
                reason="INVALID_TIMESTAMP",
                payload=payload,
                message=f"System clock anomaly detected: issued_at={payload.issued_at} is in the future relative to current={now}",
            )

        # 5. Expiration check (expires_at == 0 indicates perpetual license)
        if payload.expires_at > 0 and now > payload.expires_at:
            return LicenseValidationResult(
                valid=False,
                status="EXPIRED",
                tampered=False,
                reason="LICENSE_EXPIRED",
                payload=payload,
                message=f"License expired at epoch {payload.expires_at} (current time {now})",
            )

        # 6. Negative duration check (expires_at must be >= issued_at if non-perpetual)
        if payload.expires_at > 0 and payload.expires_at < payload.issued_at:
            return LicenseValidationResult(
                valid=False,
                status="INVALID_TIMESTAMP",
                tampered=True,
                reason="INVALID_TIMESTAMP",
                payload=payload,
                message=f"License timestamp anomaly: expires_at ({payload.expires_at}) is prior to issued_at ({payload.issued_at})",
            )

        # 6. Hardware binding check
        if payload.node_fingerprint != "*":
            target_node = current_fingerprint if current_fingerprint is not None else get_hardware_fingerprint()
            if payload.node_fingerprint != target_node:
                return LicenseValidationResult(
                    valid=False,
                    status="HARDWARE_MISMATCH",
                    tampered=False,
                    reason="NODE_FINGERPRINT_MISMATCH",
                    payload=payload,
                    message=f"HARDWARE_MISMATCH: License bound to node {payload.node_fingerprint}, but current machine is {target_node}",
                )

        return LicenseValidationResult(
            valid=True,
            status="VALID",
            tampered=False,
            reason="VALID",
            payload=payload,
            message=f"Valid {payload.tier.value} license active for {payload.customer_name} ({payload.customer_id})",
        )

    def verify_license(
        self,
        token: str,
        current_fingerprint: Optional[str] = None,
        secret_key: Optional[str] = None,
        strict: bool = False,
    ) -> LicenseValidationResult:
        """
        Cryptographically verify an offline license token.
        When strict=True, malformed tokens raise LicenseFormatError instead of returning invalid result.
        """
        if strict:
            if not isinstance(token, str) or "." not in token:
                raise LicenseFormatError(f"Invalid license token format: {token}")
        res = self.validate_license(token, current_fingerprint=current_fingerprint, secret_key=secret_key)
        if strict and not res.valid and res.status == "MALFORMED_TOKEN":
            raise LicenseFormatError(res.message)
        return res

    def get_community_license(self) -> LicenseValidationResult:
        """
        Return the perpetual default community license allowing single-worker
        localhost sovereign operation when no enterprise license file is present.
        """
        payload = LicensePayload(
            license_id="00000000-0000-0000-0000-000000000000",
            customer_id="COMMUNITY-LOCAL",
            customer_name="DataPilot Community User",
            node_fingerprint="*",
            tier=LicenseTier.COMMUNITY,
            max_workers=1,
            issued_at=0,
            expires_at=2147483647,
            features=["desktop_eda", "local_models", "standard_export", "single_node"],
        )
        return LicenseValidationResult(
            valid=True,
            status="COMMUNITY_DEFAULT",
            payload=payload,
            message="Default air-gapped community license active (single worker, localhost)",
        )

    def load_license_file(
        self,
        path: Optional[Union[str, Path]] = None,
        current_fingerprint: Optional[str] = None,
        strict: bool = False,
    ) -> LicenseValidationResult:
        """
        Load and validate license file from the given path, the DATAPILOT_LICENSE_FILE
        environment variable, or default `.datapilot/node.license`.
        Missing file safely falls back to Community license.
        Corrupted or tampered file fails loudly with explicit error (or LicenseFormatError when strict=True).
        """
        if path is None:
            env_path = os.getenv("DATAPILOT_LICENSE_FILE")
            file_path = Path(env_path) if env_path else Path(".datapilot/node.license")
        else:
            file_path = Path(path)

        if not file_path.exists() or not file_path.is_file():
            if strict and path is not None:
                raise LicenseFormatError(f"License file not found: {file_path}")
            logger.info("No license file found at %s. Falling back to Community license.", file_path)
            return self.get_community_license()

        try:
            token = file_path.read_text(encoding="utf-8").strip()
        except Exception as err:
            logger.error("Unable to read license file %s: %s", file_path, err)
            if strict:
                raise LicenseFormatError(f"Could not read license file {file_path}: {err}") from err
            return LicenseValidationResult(
                valid=False,
                status="MALFORMED_TOKEN",
                reason="MALFORMED_TOKEN",
                payload=None,
                message=f"Could not read license file: {err}",
            )

        if not token:
            logger.error("License file %s is empty", file_path)
            if strict:
                raise LicenseFormatError(f"License file {file_path} is empty")
            return LicenseValidationResult(
                valid=False,
                status="MALFORMED_TOKEN",
                reason="MALFORMED_TOKEN",
                payload=None,
                message=f"License file {file_path} is empty",
            )

        res = self.validate_license(token, current_fingerprint=current_fingerprint)
        if strict and not res.valid and res.status == "MALFORMED_TOKEN":
            raise LicenseFormatError(res.message)
        return res

    def save_license_file(self, token: str, path: Optional[Union[str, Path]] = None) -> Path:
        """
        Persist a valid license token to disk, creating parent directories if needed.
        Returns the absolute Path of the saved license file.
        """
        if path is None:
            env_path = os.getenv("DATAPILOT_LICENSE_FILE")
            file_path = Path(env_path) if env_path else Path(".datapilot/node.license")
        else:
            file_path = Path(path)

        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(token.strip(), encoding="utf-8")
        return file_path.resolve()
