"""MCP server: a persistent gallery for discovered Sprott strange attractors.

Exposes two tools over stdio:
  - save_attractor: append an attractor (12-letter code + diagnostics) to gallery.json
  - list_attractors: return everything saved so far

The gallery is a plain JSON file (a list of records) stored at the project root,
so it survives across sessions and is easy to inspect by hand.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

# gallery.json lives at the project root (one level up from mcp_servers/).
GALLERY_PATH = Path(__file__).resolve().parent.parent / "gallery.json"

mcp = FastMCP("attractor-gallery")


def _load_gallery() -> list[dict[str, Any]]:
    """Read the gallery file, returning [] if it's missing or unreadable."""
    if not GALLERY_PATH.exists():
        return []
    try:
        data = json.loads(GALLERY_PATH.read_text())
    except (json.JSONDecodeError, OSError):
        return []
    return data if isinstance(data, list) else []


def _save_gallery(entries: list[dict[str, Any]]) -> None:
    """Write the full gallery list back to disk."""
    GALLERY_PATH.write_text(json.dumps(entries, indent=2))


@mcp.tool()
def save_attractor(code: str, lyapunov: float, dimension: float) -> str:
    """Save an attractor to the gallery.

    Args:
        code: The 12-letter A-Y code identifying the attractor.
        lyapunov: The largest Lyapunov exponent (bits/iteration).
        dimension: The correlation dimension.

    Returns:
        A human-readable confirmation message.
    """
    entries = _load_gallery()
    entries.append({"code": code, "lyapunov": lyapunov, "dimension": dimension})
    _save_gallery(entries)
    return f"Saved attractor {code} (gallery now holds {len(entries)} attractors)."


@mcp.tool()
def list_attractors() -> list[dict[str, Any]]:
    """List every attractor saved in the gallery so far."""
    return _load_gallery()


if __name__ == "__main__":
    mcp.run()
