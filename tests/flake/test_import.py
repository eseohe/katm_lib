"""Smoke tests: the package imports and exposes its public API."""

import katm.flake as flake


def test_version():
    assert isinstance(flake.__version__, str)


def test_public_api():
    for name in flake.__all__:
        assert hasattr(flake, name), name
    for name in ["FLaKE", "FLaKEConfig", "PRESETS", "extract_flake_keyphrases",
                 "extract_flake_keyphrases_streaming", "extract_flake_keyphrases_partitioned",
                 "select_facility_location", "iter_text_files", "iter_parquet_texts", "plan_semantic_run"]:
        assert name in flake.__all__, name
