"""
DataPilot OS — Privacy-Preserving Controlled Network Policy & SSRF Guard.
Manages persistent air-gap/egress policy in `.datapilot/network_policy.json`,
strictly blocks SSRF targets (localhost, .local, loopback, private, link-local,
cloud metadata, multicast, unspecified, non-global/mapped IPs), enforces domain
allowlists, redacts outbound secrets/PII, and records PII-free outbound audit logs.
"""
from __future__ import annotations

import collections
import ipaddress
import json
import logging
import os
import re
import socket
import tempfile
import threading
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple, Union

from backend.agent.security import redact_secrets
from backend.governance.pii_sanitizer import pii_vault

logger = logging.getLogger(__name__)

_DEFAULT_POLICY_PATH = ".datapilot/network_policy.json"
_AUDIT_MAXLEN = 200

_BLOCKED_HOSTNAMES = frozenset({
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
    "local",
    "metadata",
    "metadata.google.internal",
    "metadata.goog",
    "instance-data",
})

_BLOCKED_SUFFIXES = (
    ".localhost",
    ".local",
    ".localdomain",
    ".internal",
    ".arpa",
    ".home.arpa",
    ".corp",
    ".lan",
    ".home",
    ".intranet",
)

_BLOCKED_IPV4_NETWORKS = (
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.0.0.0/24"),
    ipaddress.ip_network("192.0.2.0/24"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("198.18.0.0/15"),
    ipaddress.ip_network("198.51.100.0/24"),
    ipaddress.ip_network("203.0.113.0/24"),
    ipaddress.ip_network("224.0.0.0/4"),
    ipaddress.ip_network("240.0.0.0/4"),
)

_BLOCKED_IPV6_NETWORKS = (
    ipaddress.ip_network("::/128"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("100::/64"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("ff00::/8"),
)

_DOMAIN_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")


def _is_valid_domain_pattern(pattern: str) -> bool:
    """Validate a hostname or `*.domain.tld` allowlist pattern (never bare `*`)."""
    if not pattern or len(pattern) > 253:
        return False
    candidate = pattern[2:] if pattern.startswith("*.") else (pattern[1:] if pattern.startswith(".") else pattern)
    if not candidate or "*" in candidate or "." not in candidate:
        return False
    labels = candidate.split(".")
    if any(not _DOMAIN_LABEL_RE.match(lbl) for lbl in labels):
        return False
    if labels[-1].isdigit():
        return False
    return True


def _normalize_domain_entry(raw: Any, *, strict: bool) -> Optional[str]:
    if not isinstance(raw, str):
        if strict:
            raise ValueError(f"Domain entry must be a string, got {type(raw).__name__}.")
        return None
    cleaned = raw.strip().lower().rstrip(".")
    if not cleaned:
        return None
    if any(ch in cleaned for ch in ("/", "\\", ":", "@", "?", "#", " ", "\t", "\r", "\n", "\0")):
        if strict:
            raise ValueError(f"Invalid domain pattern '{raw}'. Provide hostnames only (no scheme, path, or port).")
        return cleaned
    try:
        prefix = ""
        rest = cleaned
        if cleaned.startswith("*."):
            prefix = "*."
            rest = cleaned[2:]
        elif cleaned.startswith("."):
            prefix = "."
            rest = cleaned[1:]
        ascii_rest = rest.encode("idna").decode("ascii").lower() if rest else ""
        normalized = f"{prefix}{ascii_rest}"
    except UnicodeError as exc:
        if strict:
            raise ValueError(f"Invalid internationalized domain '{raw}': {exc}") from exc
        return cleaned

    if strict and not _is_valid_domain_pattern(normalized):
        raise ValueError(f"Invalid allowed domain pattern '{raw}'.")
    return normalized


def _matches_allowed_domains(host: str, allowed_domains: Sequence[str]) -> bool:
    """Match an ASCII lowercase hostname against a non-empty allowlist."""
    for raw_pattern in allowed_domains:
        pattern = str(raw_pattern or "").strip().lower().rstrip(".")
        if not _is_valid_domain_pattern(pattern):
            continue
        if pattern.startswith("*."):
            base = pattern[2:]
            if host.endswith("." + base):
                return True
        elif pattern.startswith("."):
            base = pattern[1:]
            if host == base or host.endswith(pattern):
                return True
        else:
            if host == pattern or host.endswith("." + pattern):
                return True
    return False


def _parse_ip_literal(host: str) -> Optional[Union[ipaddress.IPv4Address, ipaddress.IPv6Address]]:
    """Parse standard IPv4/IPv6 as well as obfuscated decimal/octal/hex/shortened IPv4 literals."""
    if not host:
        return None
    clean = host.split("%", 1)[0]
    try:
        return ipaddress.ip_address(clean)
    except ValueError:
        pass
    try:
        packed = socket.inet_aton(clean)
        return ipaddress.IPv4Address(packed)
    except OSError:
        return None


def _is_blocked_ip(ip_obj: Union[ipaddress.IPv4Address, ipaddress.IPv6Address]) -> Optional[str]:
    """Return block reason if IP (or embedded IPv4-mapped/6to4/Teredo IP) is non-public/unsafe."""
    candidates: List[Union[ipaddress.IPv4Address, ipaddress.IPv6Address]] = [ip_obj]
    if isinstance(ip_obj, ipaddress.IPv6Address):
        if ip_obj.ipv4_mapped is not None:
            candidates.append(ip_obj.ipv4_mapped)
        if ip_obj.sixtofour is not None:
            candidates.append(ip_obj.sixtofour)
        if ip_obj.teredo is not None:
            candidates.extend(ip_obj.teredo)

    for cand in candidates:
        if cand.is_loopback:
            return f"loopback IP {cand}"
        if cand.is_link_local:
            return f"link-local IP {cand}"
        if cand.is_multicast:
            return f"multicast IP {cand}"
        if cand.is_unspecified:
            return f"unspecified IP {cand}"
        if cand.is_private:
            return f"private IP {cand}"
        if cand.is_reserved:
            return f"reserved IP {cand}"
        if not cand.is_global:
            return f"non-global IP {cand}"
        if isinstance(cand, ipaddress.IPv4Address):
            if any(cand in net for net in _BLOCKED_IPV4_NETWORKS):
                return f"blocked IPv4 range ({cand})"
        else:
            if any(cand in net for net in _BLOCKED_IPV6_NETWORKS):
                return f"blocked IPv6 range ({cand})"
    return None


def _extract_domain(target: str) -> str:
    text = str(target or "").strip()
    if not text:
        return ""
    if "://" in text:
        try:
            parsed = urllib.parse.urlsplit(text)
            if parsed.hostname:
                return parsed.hostname.strip().lower().rstrip(".")
        except ValueError:
            pass
    return text.split("/", 1)[0].split("?", 1)[0].strip().lower()


class NetworkPolicyManager:
    """Thread-safe controller for DataPilot OS air-gap mode, SSRF guard, outbound PII redaction, and audit."""

    def __init__(self, policy_file: Optional[Union[str, Path]] = None) -> None:
        self._policy_file_override: Optional[Path] = Path(policy_file) if policy_file is not None else None
        self._lock = threading.RLock()
        self._audit_log: Deque[Dict[str, Any]] = collections.deque(maxlen=_AUDIT_MAXLEN)

    @property
    def policy_file(self) -> Path:
        if self._policy_file_override is not None:
            return self._policy_file_override
        env_path = os.getenv("DATAPILOT_NETWORK_POLICY_FILE", "").strip()
        return Path(env_path or _DEFAULT_POLICY_PATH)

    def _default_policy(self) -> Dict[str, Any]:
        return {
            "air_gap_mode": True,
            "allow_web_search": False,
            "allow_network_mcp": False,
            "allow_cloud_llm": False,
            "allowed_domains": [],
            "pii_redact_outbound": True,
        }

    def _normalize_loaded_policy(self, raw: Any) -> Dict[str, Any]:
        policy = self._default_policy()
        if not isinstance(raw, dict):
            return policy

        allow_web_search = raw.get("allow_web_search") is True
        allow_network_mcp = raw.get("allow_network_mcp") is True
        allow_cloud_llm = raw.get("allow_cloud_llm") is True
        pii_redact = False if raw.get("pii_redact_outbound") is False else True

        domains: List[str] = []
        seen: set[str] = set()
        raw_domains = raw.get("allowed_domains")
        if isinstance(raw_domains, list):
            for item in raw_domains:
                norm = _normalize_domain_entry(item, strict=False)
                if norm and norm not in seen:
                    seen.add(norm)
                    domains.append(norm)

        policy["allow_web_search"] = allow_web_search
        policy["allow_network_mcp"] = allow_network_mcp
        policy["allow_cloud_llm"] = allow_cloud_llm
        policy["allowed_domains"] = domains
        policy["pii_redact_outbound"] = pii_redact
        policy["air_gap_mode"] = not (allow_web_search or allow_network_mcp or allow_cloud_llm)
        return policy

    def _load_policy_unlocked(self) -> Dict[str, Any]:
        path = self.policy_file
        if not path.is_file():
            return self._default_policy()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to parse network policy file '%s'; failing closed to air-gap defaults: %s", path, exc)
            return self._default_policy()
        if not isinstance(raw, dict):
            logger.warning("Network policy file '%s' must contain a JSON object; failing closed.", path)
            return self._default_policy()
        return self._normalize_loaded_policy(raw)

    def _save_policy_unlocked(self, policy: Dict[str, Any]) -> None:
        path = self.policy_file
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(policy, indent=2) + "\n"

        fd, tmp_name = tempfile.mkstemp(prefix=".network_policy_", suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_name, path)
        except Exception:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
            raise

    def get_policy(self) -> Dict[str, Any]:
        """Return the current persisted network policy with enforced `air_gap_mode` invariant."""
        with self._lock:
            policy = self._load_policy_unlocked()
            policy["allowed_domains"] = list(policy["allowed_domains"])
            return policy

    def update_policy(
        self,
        updates: Optional[Dict[str, Any]] = None,
        *,
        air_gap_mode: Optional[bool] = None,
        allow_web_search: Optional[bool] = None,
        allow_network_mcp: Optional[bool] = None,
        allow_cloud_llm: Optional[bool] = None,
        allowed_domains: Optional[Sequence[str]] = None,
        pii_redact_outbound: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Validate, persist, and return the updated network policy."""
        merged: Dict[str, Any] = {}
        if updates is not None:
            if not isinstance(updates, dict):
                raise ValueError("Policy updates must be a mapping.")
            merged.update(updates)
        if air_gap_mode is not None:
            merged["air_gap_mode"] = air_gap_mode
        if allow_web_search is not None:
            merged["allow_web_search"] = allow_web_search
        if allow_network_mcp is not None:
            merged["allow_network_mcp"] = allow_network_mcp
        if allow_cloud_llm is not None:
            merged["allow_cloud_llm"] = allow_cloud_llm
        if allowed_domains is not None:
            merged["allowed_domains"] = allowed_domains
        if pii_redact_outbound is not None:
            merged["pii_redact_outbound"] = pii_redact_outbound

        with self._lock:
            current = self._load_policy_unlocked()
            next_web = current["allow_web_search"]
            next_mcp = current["allow_network_mcp"]
            next_cloud = current.get("allow_cloud_llm", False)
            next_pii = current["pii_redact_outbound"]
            next_domains = list(current["allowed_domains"])

            if "allow_web_search" in merged and merged["allow_web_search"] is not None:
                if not isinstance(merged["allow_web_search"], bool):
                    raise ValueError("allow_web_search must be a boolean.")
                next_web = merged["allow_web_search"]

            if "allow_network_mcp" in merged and merged["allow_network_mcp"] is not None:
                if not isinstance(merged["allow_network_mcp"], bool):
                    raise ValueError("allow_network_mcp must be a boolean.")
                next_mcp = merged["allow_network_mcp"]

            if "allow_cloud_llm" in merged and merged["allow_cloud_llm"] is not None:
                if not isinstance(merged["allow_cloud_llm"], bool):
                    raise ValueError("allow_cloud_llm must be a boolean.")
                next_cloud = merged["allow_cloud_llm"]

            if "pii_redact_outbound" in merged and merged["pii_redact_outbound"] is not None:
                if not isinstance(merged["pii_redact_outbound"], bool):
                    raise ValueError("pii_redact_outbound must be a boolean.")
                next_pii = merged["pii_redact_outbound"]

            if "allowed_domains" in merged and merged["allowed_domains"] is not None:
                raw_domains = merged["allowed_domains"]
                if isinstance(raw_domains, str) or not isinstance(raw_domains, (list, tuple, set)):
                    raise ValueError("allowed_domains must be a list of hostname strings.")
                cleaned_domains: List[str] = []
                seen: set[str] = set()
                for item in raw_domains:
                    norm = _normalize_domain_entry(item, strict=True)
                    if norm and norm not in seen:
                        seen.add(norm)
                        cleaned_domains.append(norm)
                next_domains = cleaned_domains

            if "air_gap_mode" in merged and merged["air_gap_mode"] is not None:
                if not isinstance(merged["air_gap_mode"], bool):
                    raise ValueError("air_gap_mode must be a boolean.")
                if merged["air_gap_mode"] is True:
                    explicit_web_true = merged.get("allow_web_search") is True
                    explicit_mcp_true = merged.get("allow_network_mcp") is True
                    explicit_cloud_true = merged.get("allow_cloud_llm") is True
                    if not explicit_web_true and not explicit_mcp_true and not explicit_cloud_true:
                        next_web = False
                        next_mcp = False
                    if not explicit_cloud_true:
                        next_cloud = False

            updated = {
                "air_gap_mode": not (next_web or next_mcp or next_cloud),
                "allow_web_search": next_web,
                "allow_network_mcp": next_mcp,
                "allow_cloud_llm": next_cloud,
                "allowed_domains": next_domains,
                "pii_redact_outbound": next_pii,
            }
            self._save_policy_unlocked(updated)
            updated["allowed_domains"] = list(updated["allowed_domains"])
            return updated

    def is_air_gapped(self) -> bool:
        """Return True when web search, network MCP, and cloud LLM are all disabled."""
        return bool(self.get_policy()["air_gap_mode"])

    def can_call_external_llm(self) -> bool:
        """Return True when outbound cloud/remote LLM endpoints are permitted by policy."""
        pol = self.get_policy()
        return bool(pol.get("allow_cloud_llm") or not pol.get("air_gap_mode"))

    def validate_outbound_url(self, url: str, *, require_https: bool = True) -> Tuple[bool, str]:
        """Validate outbound URL scheme, block SSRF targets/IPs, and enforce `allowed_domains`."""
        if not isinstance(url, str) or not url.strip():
            return False, "URL must be a non-empty string."

        cleaned = url.strip()
        if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in cleaned):
            return False, "URL contains illegal whitespace or control characters."
        if "\\" in cleaned:
            return False, "URL cannot contain backslashes."

        try:
            parsed = urllib.parse.urlsplit(cleaned)
        except ValueError as exc:
            return False, f"Malformed URL: {exc}"

        scheme = (parsed.scheme or "").lower()
        if scheme == "http" and require_https:
            return False, "HTTPS is required for outbound URLs (http:// is blocked)."
        if scheme not in ("http", "https"):
            return False, f"Unsupported URL scheme '{scheme or 'none'}': only http(s) allowed."

        if not parsed.netloc:
            return False, "URL must include a network host."
        if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
            return False, "URLs containing embedded userinfo credentials are not allowed."

        try:
            port = parsed.port
        except ValueError:
            return False, "URL contains an invalid port."

        raw_host = parsed.hostname
        if not raw_host:
            return False, "URL must include a valid hostname."
        if "%" in raw_host:
            return False, "Scoped IPv6 zone identifiers are not allowed."

        host = raw_host.strip().lower().rstrip(".")
        if not host:
            return False, "URL must include a valid hostname."

        try:
            ascii_host = host.encode("idna").decode("ascii").lower().rstrip(".")
        except UnicodeError:
            return False, f"Invalid internationalized hostname '{host}'."

        if ascii_host in _BLOCKED_HOSTNAMES or any(ascii_host.endswith(sfx) for sfx in _BLOCKED_SUFFIXES):
            return False, f"SSRF protection blocked internal/local hostname '{ascii_host}'."

        ip_literal = _parse_ip_literal(ascii_host)
        if ip_literal is not None:
            block_reason = _is_blocked_ip(ip_literal)
            if block_reason:
                return False, f"SSRF protection blocked {block_reason}."
        else:
            if "." not in ascii_host:
                return False, f"SSRF protection blocked single-label hostname '{ascii_host}'."

            labels = ascii_host.split(".")
            if any(not _DOMAIN_LABEL_RE.match(lbl) for lbl in labels) or labels[-1].isdigit():
                return False, f"Invalid hostname format '{ascii_host}'."

            target_port = port if port is not None else (443 if scheme == "https" else 80)
            try:
                addr_infos = socket.getaddrinfo(ascii_host, target_port)
            except socket.gaierror:
                addr_infos = []

            for info in addr_infos:
                sockaddr = info[4] if len(info) > 4 else ()
                if not sockaddr:
                    continue
                resolved_raw = str(sockaddr[0]).split("%", 1)[0]
                try:
                    resolved_ip = ipaddress.ip_address(resolved_raw)
                except ValueError:
                    return False, f"SSRF protection rejected unparseable resolved IP '{resolved_raw}'."
                block_reason = _is_blocked_ip(resolved_ip)
                if block_reason:
                    return False, f"SSRF protection blocked resolved {block_reason} for '{ascii_host}'."

        policy = self.get_policy()
        allowed_domains = policy.get("allowed_domains") or []
        if allowed_domains:
            if not _matches_allowed_domains(ascii_host, allowed_domains):
                return False, f"Hostname '{ascii_host}' is not in allowed_domains."

        return True, "OK"

    def sanitize_outbound_text(self, text: str) -> Tuple[str, bool]:
        """Redact secrets and PII from outbound text when `pii_redact_outbound` is enabled."""
        if text is None:
            return "", False
        if not isinstance(text, str):
            text = str(text)
        if not text:
            return "", False

        policy = self.get_policy()
        if not policy.get("pii_redact_outbound", True):
            return text, False

        after_secrets = redact_secrets(text)
        after_pii, entries = pii_vault.tokenize_text(after_secrets, field="outbound_network")
        was_redacted = (after_pii != text) or bool(entries)
        return after_pii, was_redacted

    def _sanitize_audit_field(self, value: str) -> Tuple[str, bool]:
        if not value:
            return "", False
        after_secrets = redact_secrets(value)
        after_pii, entries = pii_vault.tokenize_text(after_secrets, field="outbound_audit")
        return after_pii, (after_pii != value) or bool(entries)

    def record_outbound_audit(
        self,
        kind: str,
        target: str,
        status: str,
        detail: str = "",
        *,
        redacted: Optional[bool] = None,
        redacted_flag: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Append a bounded, PII-free outbound network audit entry."""
        raw_target = str(target or "").strip()
        raw_detail = str(detail or "").strip()
        raw_domain = _extract_domain(raw_target)

        safe_target, target_redacted = self._sanitize_audit_field(raw_target)
        safe_detail, detail_redacted = self._sanitize_audit_field(raw_detail)
        safe_domain, domain_redacted = self._sanitize_audit_field(raw_domain)

        explicit_flag = redacted_flag if redacted_flag is not None else redacted
        effective_redacted = bool(explicit_flag) or target_redacted or detail_redacted or domain_redacted

        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "kind": str(kind or "unknown").strip()[:64],
            "domain": safe_domain[:255],
            "target": safe_target[:512],
            "status": str(status or "unknown").strip()[:64],
            "detail": safe_detail[:300],
            "redacted_flag": effective_redacted,
        }
        with self._lock:
            self._audit_log.append(entry)
        return dict(entry)

    def get_audit_log(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return up to `limit` most recent PII-free outbound audit entries."""
        try:
            limit_val = int(limit)
        except (TypeError, ValueError):
            limit_val = 50
        if limit_val <= 0:
            return []
        with self._lock:
            entries = list(self._audit_log)[-limit_val:]
        return [dict(item) for item in entries]


network_policy_manager = NetworkPolicyManager()


def get_policy() -> Dict[str, Any]:
    return network_policy_manager.get_policy()


def update_policy(
    updates: Optional[Dict[str, Any]] = None,
    *,
    air_gap_mode: Optional[bool] = None,
    allow_web_search: Optional[bool] = None,
    allow_network_mcp: Optional[bool] = None,
    allow_cloud_llm: Optional[bool] = None,
    allowed_domains: Optional[Sequence[str]] = None,
    pii_redact_outbound: Optional[bool] = None,
) -> Dict[str, Any]:
    return network_policy_manager.update_policy(
        updates,
        air_gap_mode=air_gap_mode,
        allow_web_search=allow_web_search,
        allow_network_mcp=allow_network_mcp,
        allow_cloud_llm=allow_cloud_llm,
        allowed_domains=allowed_domains,
        pii_redact_outbound=pii_redact_outbound,
    )


def is_air_gapped() -> bool:
    return network_policy_manager.is_air_gapped()


def can_call_external_llm() -> bool:
    return network_policy_manager.can_call_external_llm()


def validate_outbound_url(url: str, *, require_https: bool = True) -> Tuple[bool, str]:
    return network_policy_manager.validate_outbound_url(url, require_https=require_https)


def sanitize_outbound_text(text: str) -> Tuple[str, bool]:
    return network_policy_manager.sanitize_outbound_text(text)


def record_outbound_audit(
    kind: str,
    target: str,
    status: str,
    detail: str = "",
    *,
    redacted: Optional[bool] = None,
    redacted_flag: Optional[bool] = None,
) -> Dict[str, Any]:
    return network_policy_manager.record_outbound_audit(
        kind,
        target,
        status,
        detail,
        redacted=redacted,
        redacted_flag=redacted_flag,
    )


def get_audit_log(limit: int = 50) -> List[Dict[str, Any]]:
    return network_policy_manager.get_audit_log(limit=limit)
