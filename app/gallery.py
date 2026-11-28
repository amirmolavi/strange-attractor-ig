"""Persistence for the saved-attractor gallery.

The gallery is a plain JSON list of `{code, lyapunov, dimension}` records at the
project root. **This file is shared with `mcp_servers/attractor_gallery.py`** —
attractors saved from the web UI are visible to the MCP `list_attractors` tool and
vice versa, so the record shape here must stay compatible with that server.

No web concerns here; `main.py` is the only caller.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# gallery.json lives at the project root (one level up from app/).
GALLERY_PATH = Path(__file__).resolve().parent.parent / "gallery.json"


def load() -> list[dict[str, Any]]:
    """Read the gallery, returning [] if it's missing, corrupt, or not a list."""
    if not GALLERY_PATH.exists():
        return []
    try:
        data = json.loads(GALLERY_PATH.read_text())
    except (json.JSONDecodeError, OSError):
        return []
    if not isinstance(data, list):
        return []
    # Drop anything that doesn't carry a usable code — the file is hand-editable.
    return [e for e in data if isinstance(e, dict) and isinstance(e.get("code"), str)]


def save(entries: list[dict[str, Any]]) -> None:
    """Write the full gallery list back to disk."""
    GALLERY_PATH.write_text(json.dumps(entries, indent=2))


def add(code: str, lyapunov: float, dimension: float) -> list[dict[str, Any]]:
    """Add an attractor, ignoring duplicates. Returns the updated gallery."""
    entries = load()
    if not any(e["code"] == code for e in entries):
        entries.append({
            "code": code,
            "lyapunov": round(lyapunov, 4),
            "dimension": round(dimension, 3),
        })
        save(entries)
    return entries


def remove(code: str) -> tuple[list[dict[str, Any]], bool]:
    """Remove one attractor by code. Returns (updated gallery, whether it existed)."""
    entries = load()
    kept = [e for e in entries if e["code"] != code]
    existed = len(kept) != len(entries)
    if existed:
        save(kept)
    return kept, existed


def clear() -> int:
    """Empty the gallery. Returns how many entries were removed."""
    count = len(load())
    save([])
    return count
