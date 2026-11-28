"""Pydantic models for the strange attractor API request/response payloads."""

from __future__ import annotations

import math

from pydantic import BaseModel, Field, field_validator

# Coefficients may leave the A-Y lattice, but not by an unbounded amount: far
# outside this range every orbit simply diverges.
COEFF_LIMIT = 10.0


class AttractorResponse(BaseModel):
    """Response payload for a generated attractor.

    Field names are chosen to match the frontend's expectations:
    - 'x' and 'y' for orbit coordinates
    - 'dimension' for correlation dimension
    - 'lyapunov' for Lyapunov exponent
    """

    code: str | None = Field(
        default=None,
        description=(
            "12-letter A-Y code identifying the attractor, or null when the "
            "coefficients are off the 0.1 grid and therefore have no code"
        ),
        min_length=12,
        max_length=12,
        pattern=r"^[A-Y]{12}$",
    )
    on_grid: bool = Field(
        default=True,
        description="Whether every coefficient sits on the 0.1-step A-Y lattice",
    )
    nearest_code: str | None = Field(
        default=None,
        description=(
            "For off-grid coefficients, the code of the closest lattice point — a "
            "label for orientation, not an equivalent attractor"
        ),
        min_length=12,
        max_length=12,
        pattern=r"^[A-Y]{12}$",
    )
    coefficients: list[float] = Field(
        ...,
        description="12 coefficients of the quadratic map",
        min_length=12,
        max_length=12,
    )
    lyapunov: float = Field(
        ...,
        description="Largest Lyapunov exponent in bits/iteration",
    )
    dimension: float = Field(
        ...,
        description="Estimated correlation dimension (Grassberger-Procaccia)",
    )
    num_points: int = Field(
        ...,
        description="Number of orbit points returned",
    )
    x: list[float] = Field(
        ...,
        description="x-coordinates of the attractor orbit",
    )
    y: list[float] = Field(
        ...,
        description="y-coordinates of the attractor orbit",
    )


class CoefficientRequest(BaseModel):
    """Twelve exact coefficients, for the advanced entry path.

    Values are not restricted to the A-Y lattice — that is the point of this
    endpoint — but are bounded to keep the iteration numerically sane.
    """

    coefficients: list[float] = Field(
        ...,
        description="a1…a12 of the quadratic map, in order",
        min_length=12,
        max_length=12,
    )

    @field_validator("coefficients")
    @classmethod
    def _finite_and_bounded(cls, values: list[float]) -> list[float]:
        for i, a in enumerate(values, start=1):
            if not math.isfinite(a):
                raise ValueError(f"a{i} must be a finite number, got {a}")
            if abs(a) > COEFF_LIMIT:
                raise ValueError(
                    f"a{i} must be within ±{COEFF_LIMIT}, got {a}"
                )
        return values


class GalleryEntry(BaseModel):
    """One saved attractor.

    Matches the record shape written by `mcp_servers/attractor_gallery.py`, which
    reads and writes the same `gallery.json`.
    """

    code: str = Field(
        ...,
        description="12-letter A-Y code identifying the attractor",
        min_length=12,
        max_length=12,
        pattern=r"^[A-Y]{12}$",
    )
    lyapunov: float = Field(..., description="Largest Lyapunov exponent in bits/iteration")
    dimension: float = Field(..., description="Estimated correlation dimension")


class GalleryResponse(BaseModel):
    """The full saved gallery."""

    count: int = Field(..., description="Number of attractors saved")
    attractors: list[GalleryEntry] = Field(..., description="Saved attractors, oldest first")


class ErrorResponse(BaseModel):
    """Error response payload."""

    detail: str = Field(..., description="Human-readable error message")
