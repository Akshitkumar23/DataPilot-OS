"""
DataPilot OS — Enterprise Command Line Interface.
Provides command-line management for offline hardware fingerprinting,
cryptographic node license issuance & verification, and headless private server daemon execution.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

# Ensure project root is in sys.path
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from backend.licensing.node_license import (
    LicenseTier,
    NodeLicenseEngine,
    get_hardware_fingerprint,
)
from backend.server_daemon import ServerDaemon, ServerDaemonConfig, LicenseEnforcementError


def create_cli_parser() -> argparse.ArgumentParser:
    """Construct top-level ArgumentParser with subcommands for DataPilot OS CLI."""
    parser = argparse.ArgumentParser(
        prog="datapilot",
        description="DataPilot OS Enterprise Sovereign Workstation CLI",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # Command: fingerprint
    subparsers.add_parser(
        "fingerprint",
        help="Display immutable local machine hardware fingerprint (DPNODE-...).",
    )

    # Command: license
    license_parser = subparsers.add_parser(
        "license",
        help="Manage offline node licenses (issue, verify, info, install).",
    )
    license_subparsers = license_parser.add_subparsers(
        dest="license_command",
        help="License actions",
    )

    # Subcommand: license verify
    verify_parser = license_subparsers.add_parser(
        "verify",
        help="Validate a cryptographic license token against the local hardware node.",
    )
    verify_parser.add_argument(
        "--file",
        dest="file",
        type=str,
        default=None,
        help="Path to license file to verify",
    )
    verify_parser.add_argument(
        "--token",
        dest="token",
        type=str,
        default=None,
        help="Direct signed license token string to verify",
    )
    verify_parser.add_argument(
        "--fingerprint",
        dest="fingerprint",
        type=str,
        default=None,
        help="Explicit hardware fingerprint to check binding against (defaults to host)",
    )
    verify_parser.add_argument(
        "--key",
        dest="key",
        type=str,
        default=None,
        help="Custom signing key override (defaults to environment or master key)",
    )

    # Subcommand: license issue
    issue_parser = license_subparsers.add_parser(
        "issue",
        help="Issue and cryptographically sign an offline node license token (Administrator only).",
    )
    issue_parser.add_argument(
        "--customer-id",
        dest="customer_id",
        required=True,
        type=str,
        help="Unique customer or tenant identifier (e.g. CUST-ACME-01)",
    )
    issue_parser.add_argument(
        "--customer-name",
        dest="customer_name",
        required=True,
        type=str,
        help="Display name of licensee organization",
    )
    issue_parser.add_argument(
        "--fingerprint",
        dest="fingerprint",
        required=True,
        type=str,
        help="Target node hardware fingerprint (DPNODE-... or wildcard '*')",
    )
    issue_parser.add_argument(
        "--tier",
        dest="tier",
        required=True,
        type=str,
        choices=["COMMUNITY", "ENTERPRISE_NODE", "ENTERPRISE_CLUSTER"],
        help="Licensed deployment tier",
    )
    issue_parser.add_argument(
        "--workers",
        dest="workers",
        type=int,
        default=1,
        help="Maximum concurrent worker processes permitted (default: 1)",
    )
    issue_parser.add_argument(
        "--days",
        dest="days",
        type=int,
        default=365,
        help="Validity duration in days (0 indicates perpetual license, default: 365)",
    )
    issue_parser.add_argument(
        "--features",
        dest="features",
        type=str,
        default=None,
        help="Comma-separated feature entitlements (e.g. intranet_daemon,multi_client)",
    )
    issue_parser.add_argument(
        "--key",
        dest="key",
        type=str,
        default=None,
        help="Custom secret master key for cryptographic HMAC signing",
    )
    issue_parser.add_argument(
        "--output-file",
        "-o",
        dest="output_file",
        type=str,
        default=None,
        help="Save issued token directly to a file destination",
    )

    # Subcommand: license info
    info_parser = license_subparsers.add_parser(
        "info",
        help="Inspect currently active license configuration and entitlements.",
    )
    info_parser.add_argument(
        "--file",
        dest="file",
        type=str,
        default=None,
        help="Path to license file (defaults to active node.license)",
    )

    # Subcommand: license install
    install_parser = license_subparsers.add_parser(
        "install",
        help="Install and activate a signed license token on this host machine.",
    )
    install_parser.add_argument(
        "target",
        type=str,
        help="File path containing license token, or direct token string",
    )
    install_parser.add_argument(
        "--dest",
        dest="dest",
        type=str,
        default=None,
        help="Destination path to persist license file (defaults to .datapilot/node.license)",
    )

    # Command: serve
    serve_parser = subparsers.add_parser(
        "serve",
        help="Launch the headless private server daemon under offline license gating.",
    )
    _add_server_arguments(serve_parser)

    # Command: server (with 'start' subcommand)
    server_parser = subparsers.add_parser(
        "server",
        help="Manage DataPilot OS private server daemon.",
    )
    server_subparsers = server_parser.add_subparsers(dest="server_command", help="Server actions")
    server_start_parser = server_subparsers.add_parser(
        "start",
        help="Start the headless server daemon under offline license gating.",
    )
    _add_server_arguments(server_start_parser)

    return parser


def _add_server_arguments(parser: argparse.ArgumentParser) -> None:
    """Helper to attach standard server daemon options to an ArgumentParser."""
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host interface to bind to (e.g. 127.0.0.1 or 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8011,
        help="Port number to listen on (default: 8011)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of uvicorn worker processes (clamped by license tier, default: 1)",
    )
    parser.add_argument(
        "--intranet",
        action="store_true",
        default=False,
        help="Enable multi-client intranet hosting mode (requires Enterprise Node license)",
    )
    parser.add_argument(
        "--license-file",
        type=str,
        default=None,
        help="Path to offline license file",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="info",
        choices=["debug", "info", "warning", "error", "critical"],
        help="Server logging level (default: info)",
    )


def handle_fingerprint() -> int:
    """Handle 'datapilot fingerprint' command."""
    fp = get_hardware_fingerprint()
    print(fp)
    return 0


def handle_license_issue(args: argparse.Namespace) -> int:
    """Handle 'datapilot license issue' command."""
    tier = LicenseTier(args.tier)
    features = [f.strip() for f in args.features.split(",") if f.strip()] if args.features else None
    
    expires_at = 0
    if args.days > 0:
        expires_at = int(time.time()) + (args.days * 86400)

    engine = NodeLicenseEngine(master_key=args.key)
    token = engine.generate_license(
        customer_id=args.customer_id,
        customer_name=args.customer_name,
        node_fingerprint=args.fingerprint,
        tier=tier,
        max_workers=args.workers,
        expires_at=expires_at,
        features=features,
    )

    if args.output_file:
        out_path = Path(args.output_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(token.strip(), encoding="utf-8")
        print(f"License successfully generated and saved to: {out_path.resolve()}")
    else:
        print(token)

    return 0


def handle_license_verify(args: argparse.Namespace) -> int:
    """Handle 'datapilot license verify' command."""
    engine = NodeLicenseEngine(master_key=args.key)
    target_fp = args.fingerprint or get_hardware_fingerprint()

    if args.token:
        result = engine.validate_license(args.token, current_fingerprint=target_fp)
    else:
        result = engine.load_license_file(path=args.file, current_fingerprint=target_fp)

    if not result.valid:
        print(f"FAILED: {result.message} (status: {result.status})", file=sys.stderr)
        return 1

    payload = result.payload
    print("==================================================")
    print("DATAPILOT OS NODE LICENSE — VERIFICATION PASSED")
    print("==================================================")
    print(f"Status:            {result.status}")
    print(f"Tier:              {payload.tier.value if payload else 'COMMUNITY'}")
    print(f"Customer Name:     {payload.customer_name if payload else 'Community'}")
    print(f"Customer ID:       {payload.customer_id if payload else 'COMMUNITY'}")
    print(f"Bound Fingerprint: {payload.node_fingerprint if payload else '*'}")
    print(f"Max Workers:       {payload.max_workers if payload else 1}")
    if payload and payload.expires_at > 0:
        exp_str = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(payload.expires_at))
        print(f"Expires At:        {exp_str} (epoch: {payload.expires_at})")
    else:
        print("Expires At:        PERPETUAL (No expiration)")
    print(f"Features:          {', '.join(payload.features) if payload else 'None'}")
    print("==================================================")
    return 0


def handle_license_info(args: argparse.Namespace) -> int:
    """Handle 'datapilot license info' command."""
    engine = NodeLicenseEngine()
    current_fp = get_hardware_fingerprint()
    result = engine.load_license_file(path=args.file, current_fingerprint=current_fp)
    payload = result.payload

    print("DataPilot OS Node License Status:")
    print(f"  Valid:       {result.valid}")
    print(f"  Status:      {result.status}")
    print(f"  Tier:        {payload.tier.value if payload else 'COMMUNITY'}")
    print(f"  Max Workers: {payload.max_workers if payload else 1}")
    print(f"  Message:     {result.message}")
    return 0 if result.valid else 1


def handle_license_install(args: argparse.Namespace) -> int:
    """Handle 'datapilot license install' command."""
    target = args.target.strip()
    target_path = Path(target)
    if target_path.exists() and target_path.is_file():
        token = target_path.read_text(encoding="utf-8").strip()
    else:
        token = target

    engine = NodeLicenseEngine()
    current_fp = get_hardware_fingerprint()
    result = engine.validate_license(token, current_fingerprint=current_fp)

    if not result.valid:
        print(f"INSTALLATION REJECTED: {result.message} (status: {result.status})", file=sys.stderr)
        return 1

    saved = engine.save_license_file(token, path=args.dest)
    print(f"License successfully installed to: {saved}")
    return 0


def handle_serve(args: argparse.Namespace) -> int:
    """Handle 'datapilot serve' or 'datapilot server start' command."""
    config = ServerDaemonConfig(
        host=args.host,
        port=args.port,
        workers=args.workers,
        intranet_mode=args.intranet,
        license_file=args.license_file,
        log_level=args.log_level,
    )
    daemon = ServerDaemon(config=config)

    try:
        daemon.validate_startup_constraints()
    except LicenseEnforcementError as err:
        print(f"STARTUP ERROR: {err}", file=sys.stderr)
        return 1

    daemon.start()
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point dispatching to command handlers."""
    parser = create_cli_parser()
    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        return 0

    if args.command == "fingerprint":
        return handle_fingerprint()

    if args.command == "license":
        if not getattr(args, "license_command", None):
            parser.parse_args(["license", "--help"])
            return 0
        if args.license_command == "issue":
            return handle_license_issue(args)
        if args.license_command == "verify":
            return handle_license_verify(args)
        if args.license_command == "info":
            return handle_license_info(args)
        if args.license_command == "install":
            return handle_license_install(args)

    if args.command == "serve":
        return handle_serve(args)

    if args.command == "server":
        if getattr(args, "server_command", None) == "start":
            return handle_serve(args)
        parser.parse_args(["server", "--help"])
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
