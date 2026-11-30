"""Access to the built-in FLaKE implementation (``katm.flake``).

FLaKE (Facility-Location Keyphrase Extraction) ships inside KATM; there is no
separate package to install. These accessors keep ``import katm`` cheap: the
FLaKE modules (scipy, nltk, ...) are imported on first use.
"""


def flake_core():
    """``katm.flake.core`` (extract_flake_keyphrases, select_facility_location)."""
    from .flake import core
    return core


def flake_stream():
    """``katm.flake.stream`` (streaming extractor, corpus readers)."""
    from .flake import stream
    return stream
