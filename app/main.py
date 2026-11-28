"""FastAPI application for the strange attractor web app.

Thin web layer over app.engine — provides API endpoints to search for
attractors and regenerate known ones from their 12-letter codes.
"""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from app import gallery
from app.engine import (
    AttractorResult,
    generate_from_code,
    generate_from_coefficients,
    nearest_code,
    search,
)
from app.models import (
    AttractorResponse,
    CoefficientRequest,
    ErrorResponse,
    GalleryResponse,
)

app = FastAPI(
    title="Strange Attractor Explorer",
    description="Search for and visualize 2D quadratic strange attractors (Sprott 1993)",
    version="0.1.0",
)

# Compress JSON responses. Level 1, not Starlette's default 9: on a 250k-point
# payload level 9 costs ~0.66 s of CPU for ~15% less data than level 1 (~0.025 s).
# Binary orbit responses opt out (see _to_binary) — float32 barely compresses.
app.add_middleware(GZipMiddleware, minimum_size=1000, compresslevel=1)

# Orbit length for plotting. High enough that the attractor's sheets read as
# continuous lines rather than scattered dots.
DEFAULT_POINTS = 250_000
MAX_POINTS = 1_000_000

# Coordinate precision in the JSON payload. 5 decimals is far finer than a
# screen pixel and roughly halves the response size at 250k points.
COORD_DECIMALS = 5

# Response format for orbit-returning endpoints. "f32" is the compact binary form
# the UI uses; "json" (default) stays for API clients and tests.
OrbitFormat = Literal["json", "f32"]
BINARY_MEDIA_TYPE = "application/x-attractor-f32"

# Serve static files (the Plotly frontend)
STATIC_DIR = Path(__file__).parent / "static"


@app.exception_handler(RequestValidationError)
async def _validation_error(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return a clean, JSON-safe 422.

    FastAPI's default handler echoes the offending input back in the response. That
    breaks when the input holds a non-finite float — a coefficient sent as `1e400`
    decodes to `inf`, which `json.dumps` refuses, turning a validation error into a
    crash. This reports the messages only, never the raw input.
    """
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err.get("loc", ()) if p != "body")
        msg = str(err.get("msg", "invalid value")).removeprefix("Value error, ")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return JSONResponse(
        status_code=422,
        content={"detail": "; ".join(parts) or "Invalid request"},
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _clean_code(code: str) -> str:
    """Strip the optional 'E' prefix and validate the 12-letter A-Y code.

    'E' is itself a valid coefficient letter, so it is only treated as a prefix
    when removing it leaves exactly 12 letters.
    """
    clean = code[1:] if len(code) == 13 and code[0] == "E" else code
    if not re.match(r"^[A-Y]{12}$", clean):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid code format: must be 12 letters A-Y, got '{code}'",
        )
    return clean


def _meta(result: AttractorResult) -> dict:
    """Everything in the payload except the orbit itself."""
    on_grid = result.code is not None
    return {
        "code": result.code,
        "on_grid": on_grid,
        # Only meaningful off-grid; on-grid it would just repeat `code`.
        "nearest_code": None if on_grid else nearest_code(result.coefficients),
        "coefficients": result.coefficients,
        "lyapunov": result.lyapunov,
        "dimension": result.correlation_dim,
        "num_points": len(result.xs),
    }


def _to_response(result: AttractorResult) -> AttractorResponse:
    """Build the JSON API payload from an engine result."""
    return AttractorResponse(
        **_meta(result),
        x=np.round(result.xs, COORD_DECIMALS).tolist(),
        y=np.round(result.ys, COORD_DECIMALS).tolist(),
    )


def _to_binary(result: AttractorResult) -> Response:
    """Pack the payload as binary: half the bytes of JSON and no number parsing.

    Layout (little-endian):
        uint32   n        byte length of the metadata JSON
        n bytes  meta     UTF-8 JSON — the AttractorResponse fields minus x/y
        padding           zero bytes up to a multiple of 4, so the arrays align
        float32[num_points]  x
        float32[num_points]  y

    float32 keeps ~7 significant digits, finer than the JSON form's 5 decimals.
    """
    meta = json.dumps(_meta(result)).encode()
    pad = (-(4 + len(meta))) % 4
    body = b"".join((
        struct.pack("<I", len(meta)),
        meta,
        b"\0" * pad,
        result.xs.astype("<f4").tobytes(),
        result.ys.astype("<f4").tobytes(),
    ))
    # An explicit identity encoding tells GZipMiddleware to leave it alone.
    return Response(body, media_type=BINARY_MEDIA_TYPE,
                    headers={"Content-Encoding": "identity"})


def _reply(result: AttractorResult, fmt: OrbitFormat) -> AttractorResponse | Response:
    return _to_binary(result) if fmt == "f32" else _to_response(result)


_FORMAT_QUERY = Query(
    default="json",
    description='"json", or "f32" for the compact binary layout described in _to_binary',
)


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------


@app.get("/api/search", response_model=AttractorResponse)
@app.post("/api/search", response_model=AttractorResponse)
def api_search(
    max_attempts: int = Query(
        default=10000,
        ge=100,
        le=100000,
        description="Maximum number of random coefficient sets to try",
    ),
    points: int = Query(
        default=DEFAULT_POINTS,
        ge=1000,
        le=MAX_POINTS,
        description="Number of orbit points to return",
    ),
    format: OrbitFormat = _FORMAT_QUERY,
) -> AttractorResponse | Response:
    """Search for a random strange attractor.

    Generates random coefficient sets on the A-Y grid and tests each for:
    - Bounded orbit (no divergence)
    - Positive Lyapunov exponent >= 0.005 (chaotic)
    - Correlation dimension >= 1.0 (genuine strange attractor)

    Supports both GET and POST (the frontend uses POST).
    """
    result = search(max_attempts=max_attempts, num_points=points)

    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"No strange attractor found in {max_attempts} attempts",
        )

    return _reply(result, format)


@app.get(
    "/api/attractor/{code}",
    response_model=AttractorResponse,
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
def api_attractor(
    code: str,
    points: int = Query(
        default=DEFAULT_POINTS,
        ge=1000,
        le=MAX_POINTS,
        description="Number of orbit points to return",
    ),
    format: OrbitFormat = _FORMAT_QUERY,
) -> AttractorResponse | Response:
    """Regenerate a specific attractor from its 12-letter A-Y code.

    The code must be exactly 12 uppercase letters A-Y.
    Optionally may be prefixed with 'E' (paper convention).
    """
    clean_code = _clean_code(code)

    result = generate_from_code(clean_code, num_points=points)

    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"Attractor '{code}' diverges — orbit is unbounded",
        )

    return _reply(result, format)


@app.post(
    "/api/coefficients",
    response_model=AttractorResponse,
    responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
)
def api_coefficients(
    request: CoefficientRequest,
    points: int = Query(
        default=DEFAULT_POINTS,
        ge=1000,
        le=MAX_POINTS,
        description="Number of orbit points to return",
    ),
    format: OrbitFormat = _FORMAT_QUERY,
) -> AttractorResponse | Response:
    """Plot an attractor from twelve exact coefficients.

    Unlike `/api/attractor/{code}`, values need not sit on the 0.1 A-Y lattice, so
    off-grid solutions can be viewed. `code` in the response is null for off-grid
    input — such an attractor has no letter name — and `nearest_code` gives the
    closest lattice point purely for orientation.
    """
    result = generate_from_coefficients(request.coefficients, num_points=points)

    if result is None:
        raise HTTPException(
            status_code=404,
            detail="These coefficients diverge — the orbit is unbounded",
        )

    return _reply(result, format)


# ---------------------------------------------------------------------------
# Gallery — shared with the MCP server via gallery.json
# ---------------------------------------------------------------------------


@app.get("/api/gallery", response_model=GalleryResponse)
def api_gallery_list() -> GalleryResponse:
    """List every attractor saved to the gallery."""
    entries = gallery.load()
    return GalleryResponse(count=len(entries), attractors=entries)


@app.post(
    "/api/gallery/{code}",
    response_model=GalleryResponse,
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
def api_gallery_add(code: str) -> GalleryResponse:
    """Save an attractor to the gallery by code.

    Diagnostics are recomputed server-side rather than trusted from the client, so
    the stored record always matches what the engine actually produces. Adding a
    code that is already saved is a no-op.
    """
    clean_code = _clean_code(code)

    result = generate_from_code(clean_code)
    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"Attractor '{code}' diverges — nothing to save",
        )

    entries = gallery.add(clean_code, result.lyapunov, result.correlation_dim)
    return GalleryResponse(count=len(entries), attractors=entries)


@app.delete(
    "/api/gallery/{code}",
    response_model=GalleryResponse,
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
def api_gallery_remove(code: str) -> GalleryResponse:
    """Remove a single attractor from the gallery."""
    clean_code = _clean_code(code)
    entries, existed = gallery.remove(clean_code)
    if not existed:
        raise HTTPException(status_code=404, detail=f"'{clean_code}' is not in the gallery")
    return GalleryResponse(count=len(entries), attractors=entries)


@app.delete("/api/gallery", response_model=GalleryResponse)
def api_gallery_clear() -> GalleryResponse:
    """Empty the gallery."""
    gallery.clear()
    return GalleryResponse(count=0, attractors=[])


@app.get("/")
async def root() -> FileResponse:
    """Serve the main HTML page."""
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    raise HTTPException(status_code=404, detail="Frontend not built yet")


# Mount static files AFTER route definitions so "/" route takes priority
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
