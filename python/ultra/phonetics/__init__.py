"""ARPA-X (`ultra.phone-lang/v2`) phonetic representation, lattices, labels, and compositional head."""
from __future__ import annotations

from phonetics.arpax import (
    BLANK,
    EVENTS,
    SCHEMA,
    SEGMENTS,
    V1_PHONES,
    composite_name,
    composite_universe,
    factor_matrix,
    inventory,
    parse_composite,
    phon_distance,
    seg_distance,
    split_stress,
    syllabify,
    to_broad,
    to_surface,
    to_v1,
    word_composites,
)

__all__ = [
    "BLANK",
    "EVENTS",
    "SCHEMA",
    "SEGMENTS",
    "V1_PHONES",
    "composite_name",
    "composite_universe",
    "factor_matrix",
    "inventory",
    "parse_composite",
    "phon_distance",
    "seg_distance",
    "split_stress",
    "syllabify",
    "to_broad",
    "to_surface",
    "to_v1",
    "word_composites",
]
