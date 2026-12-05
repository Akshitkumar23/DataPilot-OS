"""Canonical bounded contracts for Mermaid, offline GeoJSON, and scientific 3D."""

from __future__ import annotations

import json

from backend.core import display_bundle as display


MIME_MERMAID = "application/vnd.datapilot.mermaid+json"
MIME_GEO = "application/vnd.datapilot.geo+json"
MIME_SCENE3D = "application/vnd.datapilot.scene3d+json"


def _block(bundle: list[dict], mime: str) -> dict | None:
    return next((item for item in bundle if item.get("mime") == mime), None)


def _encoded(bundle: list[dict]) -> str:
    return json.dumps(bundle, sort_keys=True, ensure_ascii=False, default=str)


def test_canonical_mime_constants_are_stable():
    assert display.MIME_MERMAID == MIME_MERMAID
    assert display.MIME_GEO == MIME_GEO
    assert display.MIME_SCENE3D == MIME_SCENE3D


def test_mermaid_validates_source_and_edge_budgets_with_explicit_fallback():
    valid = display.build_display_bundle({"mermaid": {"version": 1, "source": "graph TD\nA-->B"}})
    block = _block(valid, MIME_MERMAID)
    assert block and block["kind"] == "mermaid"
    assert block["data"]["source"] == "graph TD\nA-->B"

    too_large = display.build_display_bundle({"mermaid": {"version": 1, "source": "x" * 50_001}})
    assert _block(too_large, MIME_MERMAID) is None
    assert too_large and "limit" in _encoded(too_large).lower()
    assert len(_encoded(too_large).encode("utf-8")) < 128 * 1024

    edge_bomb = "graph TD\n" + "\n".join(f"A{i}-->B{i}" for i in range(501))
    rejected = display.build_display_bundle({"mermaid": {"version": 1, "source": edge_bomb}})
    assert _block(rejected, MIME_MERMAID) is None
    assert rejected and "edge" in _encoded(rejected).lower()


def _simple_geojson() -> dict:
    return {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {"name": "Origin"},
            "geometry": {"type": "Point", "coordinates": [0.0, 0.0]},
        }],
    }


def test_geo_accepts_bounded_offline_geojson_and_rejects_urls_depth_and_feature_bombs():
    valid = display.build_display_bundle({
        "geo": {"version": 1, "map_id": "map_sha256_abc", "geojson": _simple_geojson(), "series": []},
    })
    block = _block(valid, MIME_GEO)
    assert block and block["kind"] == "geo"
    assert block["data"]["map_id"] == "map_sha256_abc"
    assert "http://" not in _encoded(valid) and "https://" not in _encoded(valid)

    remote = _simple_geojson()
    remote["features"][0]["properties"]["texture_url"] = "https://attacker.invalid/map.png"
    rejected_url = display.build_display_bundle({
        "geo": {"version": 1, "map_id": "remote", "geojson": remote},
    })
    assert _block(rejected_url, MIME_GEO) is None
    assert "attacker.invalid" not in _encoded(rejected_url)

    nested: dict = {"type": "Point", "coordinates": [0, 0]}
    for _ in range(18):
        nested = {"type": "GeometryCollection", "geometries": [nested]}
    depth_bomb = {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "properties": {}, "geometry": nested}],
    }
    rejected_depth = display.build_display_bundle({
        "geo": {"version": 1, "map_id": "deep", "geojson": depth_bomb},
    })
    assert _block(rejected_depth, MIME_GEO) is None

    feature_bomb = {"type": "FeatureCollection", "features": [_simple_geojson()["features"][0]] * 5_001}
    rejected_features = display.build_display_bundle({
        "geo": {"version": 1, "map_id": "many", "geojson": feature_bomb},
    })
    assert _block(rejected_features, MIME_GEO) is None
    assert len(_encoded(rejected_features).encode("utf-8")) < 128 * 1024


def test_geo_artifact_reference_is_local_opaque_and_contains_no_raw_path_or_url():
    bundle = display.build_display_bundle({
        "geo": {
            "version": 1,
            "map_id": "map_ref_1",
            "geojson_ref": {"artifact_id": "art_geo_123", "fingerprint": "sha256:abc"},
            "series": [],
        },
    })
    block = _block(bundle, MIME_GEO)
    assert block
    encoded = _encoded(bundle)
    assert "art_geo_123" in encoded
    assert "C:\\" not in encoded and "file://" not in encoded and "http" not in encoded


def test_scene3d_accepts_declarative_scatter_and_rejects_code_urls_and_point_bombs():
    valid = display.build_display_bundle({
        "scene3d": {
            "version": 1,
            "scene_type": "scatter3d",
            "axes": {"x": "A", "y": "B", "z": "C"},
            "points": [[0, 0, 0], [1, 2, 3]],
        },
    })
    block = _block(valid, MIME_SCENE3D)
    assert block and block["kind"] == "scene3d"

    for forbidden in (
        {"shader": "void main(){}"},
        {"script": "alert(1)"},
        {"texture_url": "https://attacker.invalid/texture.png"},
        {"model_url": "file:///C:/secret.obj"},
    ):
        payload = {"version": 1, "scene_type": "mesh", "vertices": [[0, 0, 0]], "triangles": [], **forbidden}
        rejected = display.build_display_bundle({"scene3d": payload})
        assert _block(rejected, MIME_SCENE3D) is None
        serialized = _encoded(rejected)
        assert "attacker.invalid" not in serialized and "alert(1)" not in serialized and "secret.obj" not in serialized

    point_bomb = [[0, 0, 0]] * 100_001
    rejected_points = display.build_display_bundle({
        "scene3d": {"version": 1, "scene_type": "scatter3d", "points": point_bomb},
    })
    assert _block(rejected_points, MIME_SCENE3D) is None
    assert len(_encoded(rejected_points).encode("utf-8")) < 128 * 1024


def test_display_blocks_are_json_bounded_and_never_fall_through_to_executable_html():
    hostile = display.build_display_bundle({
        "mermaid": {"version": 1, "source": "graph TD\nA[<script>alert(1)</script>]-->B"},
        "html_sandbox": "<script>window.top.location='https://attacker.invalid'</script>",
    })
    mermaid = _block(hostile, MIME_MERMAID)
    assert mermaid, "Mermaid source remains declarative for the strict renderer"
    assert mermaid["priority"] > max(
        item["priority"] for item in hostile if item.get("mime", "").startswith("text/html")
    )
    assert len(_encoded(hostile).encode("utf-8")) < 128 * 1024

