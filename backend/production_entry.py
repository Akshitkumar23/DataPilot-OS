"""PyInstaller entry point for the packaged DataPilot backend service.

The Electron shell and frontend API client use ``DATAPILOT_BACKEND_PORT`` with
8011 as the public default.  The packaged backend must honour the same contract
or the desktop UI reports every backend-dependent service (including Ollama) as
offline even when the local Ollama daemon is healthy.
"""
import os
import uvicorn

from backend.core.execution_trace import configure_root_logging


def configure_packaged_logging() -> None:
    """Write durable backend logs outside the read-only Electron package."""
    os.environ.setdefault("DATAPILOT_NO_CONSOLE_LOG", "1")
    configure_root_logging(console=False)


configure_packaged_logging()
from backend.main import app


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=int(os.getenv("DATAPILOT_BACKEND_PORT", "8011")),
        log_level="info",
        access_log=False,
    )
