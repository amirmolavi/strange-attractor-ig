"""Tests for the saved-attractor gallery.

Every test redirects `gallery.GALLERY_PATH` to a tmp file, so the real
`gallery.json` at the project root (shared with the MCP server) is never touched.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import gallery
from app.main import app

CODE = "JESDOXQTHQCP"
OTHER = "NJQBQOCXVJES"


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "gallery.json"
    monkeypatch.setattr(gallery, "GALLERY_PATH", path)
    return path


@pytest.fixture
def client(store: Path) -> TestClient:
    return TestClient(app)


class TestGalleryStore:
    def test_load_missing_file_is_empty(self, store: Path) -> None:
        assert gallery.load() == []

    def test_load_tolerates_corrupt_file(self, store: Path) -> None:
        store.write_text("{not json at all")
        assert gallery.load() == []

    def test_load_tolerates_non_list(self, store: Path) -> None:
        store.write_text('{"code": "X"}')
        assert gallery.load() == []

    def test_load_drops_records_without_a_code(self, store: Path) -> None:
        store.write_text(json.dumps([{"lyapunov": 0.1}, {"code": CODE}]))
        assert [e["code"] for e in gallery.load()] == [CODE]

    def test_add_then_load_roundtrip(self, store: Path) -> None:
        gallery.add(CODE, 0.4889, 1.1351)
        assert gallery.load() == [
            {"code": CODE, "lyapunov": 0.4889, "dimension": 1.135}
        ]

    def test_add_is_idempotent(self, store: Path) -> None:
        gallery.add(CODE, 0.5, 1.2)
        gallery.add(CODE, 0.9, 1.9)
        entries = gallery.load()
        assert len(entries) == 1
        assert entries[0]["lyapunov"] == 0.5  # first write wins, no duplicate

    def test_remove_reports_whether_it_existed(self, store: Path) -> None:
        gallery.add(CODE, 0.5, 1.2)
        _, existed = gallery.remove(CODE)
        assert existed is True
        _, existed_again = gallery.remove(CODE)
        assert existed_again is False

    def test_clear_returns_count_removed(self, store: Path) -> None:
        gallery.add(CODE, 0.5, 1.2)
        gallery.add(OTHER, 0.3, 1.2)
        assert gallery.clear() == 2
        assert gallery.load() == []

    def test_written_shape_matches_mcp_server(self, store: Path) -> None:
        """The MCP server reads this same file and expects these three keys."""
        gallery.add(CODE, 0.5, 1.2)
        record = json.loads(store.read_text())[0]
        assert set(record) == {"code", "lyapunov", "dimension"}


class TestGalleryEndpoints:
    def test_list_starts_empty(self, client: TestClient) -> None:
        resp = client.get("/api/gallery")
        assert resp.status_code == 200
        assert resp.json() == {"count": 0, "attractors": []}

    def test_add_returns_updated_gallery(self, client: TestClient) -> None:
        resp = client.post(f"/api/gallery/{CODE}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["count"] == 1
        assert data["attractors"][0]["code"] == CODE
        assert data["attractors"][0]["lyapunov"] > 0

    def test_add_accepts_e_prefix(self, client: TestClient) -> None:
        resp = client.post(f"/api/gallery/E{CODE}")
        assert resp.status_code == 200
        assert resp.json()["attractors"][0]["code"] == CODE

    def test_add_duplicate_does_not_grow_gallery(self, client: TestClient) -> None:
        client.post(f"/api/gallery/{CODE}")
        resp = client.post(f"/api/gallery/E{CODE}")
        assert resp.json()["count"] == 1

    def test_add_rejects_malformed_code(self, client: TestClient) -> None:
        assert client.post("/api/gallery/NOPE").status_code == 400

    def test_add_rejects_diverging_attractor(self, client: TestClient) -> None:
        resp = client.post("/api/gallery/YYYYYYYYYYYY")
        assert resp.status_code == 404
        assert "diverges" in resp.json()["detail"]

    def test_remove_deletes_one(self, client: TestClient) -> None:
        client.post(f"/api/gallery/{CODE}")
        client.post(f"/api/gallery/{OTHER}")
        resp = client.delete(f"/api/gallery/{CODE}")
        assert resp.status_code == 200
        assert [e["code"] for e in resp.json()["attractors"]] == [OTHER]

    def test_remove_unknown_code_is_404(self, client: TestClient) -> None:
        assert client.delete(f"/api/gallery/{CODE}").status_code == 404

    def test_clear_empties_the_gallery(self, client: TestClient) -> None:
        client.post(f"/api/gallery/{CODE}")
        resp = client.delete("/api/gallery")
        assert resp.status_code == 200
        assert resp.json() == {"count": 0, "attractors": []}
        assert client.get("/api/gallery").json()["count"] == 0

    def test_diagnostics_are_recomputed_not_client_supplied(
        self, client: TestClient
    ) -> None:
        """The stored record must match what the engine produces for that code."""
        from app.engine import decode, iterate, lyapunov

        client.post(f"/api/gallery/{CODE}")
        stored = client.get("/api/gallery").json()["attractors"][0]
        coeffs = decode(CODE)
        assert stored["lyapunov"] == pytest.approx(lyapunov(coeffs), abs=1e-4)
        assert iterate(coeffs) is not None
