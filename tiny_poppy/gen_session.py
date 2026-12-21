#!/usr/bin/env python3
"""
gen_session.py v3.3.2 — Tiny Poppy DeepSeek session generator.

Corrections over v3.3.1 (per audit):
  A. Strict attestation validation. A mapping stating `unverified` (or any
     non-positive status) is REJECTED — it can never be counted as positive.
     Only explicit positive markers (true, "verified"/"attested"/"yes",
     `status: verified`, or presence of `attested_by` with no contradicting
     status) count.
  B. Provenance flags consistent with effective status. `source_authenticity_
     verified` is now derived from effective_status == verified_source, which
     already requires mapped + material + attestation. `source_locator_mapped`
     is exposed separately, so the three facts — mapped / supplied / attested
     — remain independently traceable.
  C. Supplied source passages are injected verbatim into every prompt block
     for which material exists, along with locator and edition metadata
     (when supplied via --source-map).
  D. Balancing optimiser fixed: the over/under enumeration now iterates
     ALL values for each dimension (including those absent from a session's
     counter), and the inner swap loop allows displacing ANY non-over-value
     row from the under-session. Absent categories are now correctable.

Source-integrity model (three facts, never conflated):
  - source_locator_mapped   — a locator exists (--source-map or matrix status)
  - source_material_supplied — an actual passage is supplied (--source-material)
  - source_authenticity_verified — the operator has positively attested
     authenticity AND the locator is mapped AND the material is supplied
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import re
import shutil
import sys
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import yaml

logger = logging.getLogger("gen_session")

GENERATOR_VERSION = "3.3.2"
DEFAULT_SESSION_SIZE = 30
DEFAULT_VARIANTS = 1
DEFAULT_OUTPUT_DIR = "generated_sessions"
DEFAULT_BALANCING_ITERATIONS = 50
SESSION_FILENAME_FMT = "session_{:03d}.txt"
MANIFEST_FILENAME = "session_manifest.yaml"
REPORT_FILENAME = "generation_report.json"

TINY_POPPY_PRIMARY_SOURCE = "Autobiography of a Yogi"
TINY_POPPY_SUPPORTING = ("Bhagavad Gita", "Upanishads", "Kriya Yoga tradition")

VALID_LOCATOR_STATUSES = {"pending_source_mapping", "mapped", "not_applicable"}
VALID_SOURCE_POLICIES = {"primary_only", "primary_with_supporting_context"}
VALID_SOURCE_READINESS = {"strict", "provisional"}
VALID_SKILL_LEVELS = {"beginner", "intermediate", "advanced"}
VALID_PRIORITIES = {"low", "medium", "high"}
POSITIVE_ATTESTATION_STRINGS = {"verified", "true", "yes", "attested", "confirmed"}
NEGATIVE_ATTESTATION_STRINGS = {"unverified", "false", "no", "rejected", "denied"}
TINY_POPPY_SKILL_CATEGORIES = {
    "narrative", "chronology", "entity_identification", "event_analysis",
    "source_attribution", "spiritual_teachings", "yogic_concepts",
    "philosophy", "contextual_reference", "knowledge_synthesis",
}
TINY_POPPY_REQUIRED_STRING_FIELDS = (
    "id", "skill", "capability", "skill_name", "skill_category",
    "skill_level", "cognitive_operation", "coverage_goal", "primary_source",
    "source_scope", "evidence_focus", "evidence_granularity",
    "source_locator_status", "source_reference_note",
    "input_type", "output_type", "question_form", "answer_form",
    "scenario", "priority", "source_policy",
)
TINY_POPPY_REQUIRED_FIELDS = (
    TINY_POPPY_REQUIRED_STRING_FIELDS
    + ("source_reference_required", "supporting_sources_allowed", "difficulty")
)
TINY_POPPY_ID_PATTERN = re.compile(r"^TP-CM-\d{6}$")
TINY_POPPY_SKILL_PATTERN = re.compile(r"^TP-\d{2}-\d{3}$")

# ------------------------- vocabulary (unchanged) -------------------------
SOURCE_SCOPE_DEFINITIONS = {
    "single_passage": {"meaning": "One self-contained passage.",
                       "evidence": "One contiguous passage.",
                       "requires": "One passage.",
                       "context": "Not permitted.",
                       "inference": "Only from the passage."},
    "passage_with_context": {"meaning": "One passage plus surrounding context.",
                             "evidence": "Passage and adjacent sentences.",
                             "requires": "One passage + context.",
                             "context": "Immediate context only.",
                             "inference": "Passage + context jointly."},
    "single_episode": {"meaning": "One coherent episode.",
                       "evidence": "All passages of the episode.",
                       "requires": "All passages in episode.",
                       "context": "Within the episode.",
                       "inference": "Internal to the episode."},
    "multiple_episodes": {"meaning": "Two or more distinct episodes.",
                          "evidence": "Passages from ≥2 episodes.",
                          "requires": "≥2 passages from ≥2 episodes.",
                          "context": "Within cited episodes.",
                          "inference": "Supported by the episodes."},
    "multiple_passages": {"meaning": "Two or more passages.",
                          "evidence": "Cited passages.",
                          "requires": "≥2 passages.",
                          "context": "Within cited passages.",
                          "inference": "Jointly supported."},
    "chapter_context": {"meaning": "One chapter's content.",
                        "evidence": "Passages from one chapter.",
                        "requires": "≥1 passage from same chapter.",
                        "context": "Within chapter.",
                        "inference": "Established by the chapter."},
    "book_wide": {"meaning": "Evidence from across the book.",
                  "evidence": "Distant parts of book.",
                  "requires": "Multiple passages across book.",
                  "context": "Book-wide required.",
                  "inference": "Book-wide synthesis."},
}
SCENARIO_DEFINITIONS = {
    "normal": "Clear task answerable directly.",
    "ambiguous": "Multiple readings; reflect ambiguity.",
    "incomplete_context": "Gaps; handle without inventing.",
    "multi_passage": "Evidence from multiple passages.",
    "cross_chapter": "Evidence from multiple chapters.",
    "book_wide": "Book-wide evidence.",
    "source_boundary": "Testing narration vs. verifiable fact.",
    "conflicting_account": "Conflicts; reflect without arbitrating.",
}
INPUT_TYPE_DEFINITIONS = {
    "passage": "A prose passage.", "excerpt": "A short extract.",
    "narrative_description": "A summary of a segment.",
    "comparative_passages": "Passages for comparison.",
    "event_account": "An event description.", "timeline": "A list of events.",
    "dialogue": "Speech.", "individual_description": "Portrait of a person.",
    "relationship_context": "Relational material.", "quotation": "Verbatim extract.",
    "teaching_statement": "A teaching.", "conceptual_statement": "An idea.",
    "claim": "An assertion to assess.", "question_with_context": "Question + context.",
}
OUTPUT_TYPE_DEFINITIONS = {
    "structured_explanation": "Multi-part answer.",
    "concise_source_grounded_answer": "Short, source-grounded.",
    "evidence_based_interpretation": "Interpretation with evidence.",
    "relationship_mapping": "Structured mapping.", "comparison": "Comparison.",
    "conceptual_explanation": "Concept explanation.",
    "source_boundary_assessment": "Boundary assessment.",
    "synthesis": "Integration.", "chronological_sequence": "Ordered list.",
    "event_summary": "Event summary.", "speaker_attribution": "Attribution.",
}
EVIDENCE_FOCUS_DEFINITIONS = {
    "structural": "Narrative structure.", "temporal": "Time/sequence.",
    "entity": "People.", "event": "Events.",
    "attribution": "Who says what.", "conceptual": "Teachings.",
    "philosophical": "Philosophy.", "contextual": "Supporting references.",
    "synthesis": "Integration.",
}
EVIDENCE_GRANULARITY_DEFINITIONS = {
    "passage": "Single passage.",
    "passage_with_context": "Passage + context.",
    "episode": "One episode.", "multi_episode": "Multiple episodes.",
    "chapter": "One chapter.", "multiple_passages": "Multiple passages.",
    "book": "Book-wide.",
}
QUESTION_FORM_DEFINITIONS = {
    "contextual_question": "About a passage in context.",
    "narrative_question": "About the narrative.",
    "temporal_question": "About time/sequence.",
    "dialogue_question": "About dialogue.",
    "entity_question": "About an individual.",
    "relational_question": "About a relationship.",
    "comparative_question": "Comparison.", "attribution_question": "Attribution.",
    "claim_check_question": "Claim assessment.",
    "conceptual_question": "About a concept.",
    "direct_question": "Direct factual.",
    "event_question": "About an event.",
}
ANSWER_FORM_DEFINITIONS = {
    "structured_answer": "Multi-part.", "short_answer": "Short.",
    "ordered_list": "Ordered list.", "summary": "Summary.",
    "mapping": "Mapping.", "comparison": "Comparison.",
    "conceptual_answer": "Concept.",
    "interpretive_answer": "Interpretation.",
    "boundary_assessment": "Boundary.",
    "synthesis_answer": "Synthesis.", "attribution": "Attribution.",
}
COGNITIVE_OPERATION_DEFINITIONS = {
    "Recognize": "Identify structure.", "Identify": "Locate and name.",
    "Trace": "Follow a sequence.", "Explain": "State meaning.",
    "Order": "Arrange in sequence.", "Sequence": "Put in order.",
    "Distinguish": "Draw a boundary.", "Map": "Show relationships.",
    "Describe": "Faithful account.", "Analyze": "Decompose.",
    "Compare": "Compare with criteria.", "Attribute": "Assign to speaker.",
    "Connect": "Link.", "Relate": "Explain how items relate.",
    "Interpret": "Interpret.", "Classify": "Categorise.",
    "Answer": "Respond.", "Synthesize": "Integrate.",
    "Evaluate": "Assess support.",
}
ALL_DEFINITIONS: Dict[str, Mapping[str, Any]] = {
    "source_scope": SOURCE_SCOPE_DEFINITIONS,
    "scenario": SCENARIO_DEFINITIONS,
    "input_type": INPUT_TYPE_DEFINITIONS,
    "output_type": OUTPUT_TYPE_DEFINITIONS,
    "evidence_focus": EVIDENCE_FOCUS_DEFINITIONS,
    "evidence_granularity": EVIDENCE_GRANULARITY_DEFINITIONS,
    "question_form": QUESTION_FORM_DEFINITIONS,
    "answer_form": ANSWER_FORM_DEFINITIONS,
    "cognitive_operation": COGNITIVE_OPERATION_DEFINITIONS,
}
BALANCE_DIMENSIONS: Tuple[str, ...] = (
    "skill_category", "skill", "capability", "skill_level", "difficulty",
    "priority", "scenario", "source_scope", "evidence_focus",
    "evidence_granularity", "cognitive_operation", "input_type",
    "output_type", "question_form", "answer_form",
)

# ------------------------- effective statuses -----------------------------
EFFECTIVE_VERIFIED = "verified_source"
EFFECTIVE_PENDING_ATTESTATION = "pending_source_attestation"
EFFECTIVE_PENDING_MATERIAL = "pending_source_material"
EFFECTIVE_PENDING_MAPPING = "pending_source_mapping"
EFFECTIVE_NOT_APPLICABLE = "not_applicable"
ALL_EFFECTIVE = {
    EFFECTIVE_VERIFIED, EFFECTIVE_PENDING_ATTESTATION,
    EFFECTIVE_PENDING_MATERIAL, EFFECTIVE_PENDING_MAPPING,
    EFFECTIVE_NOT_APPLICABLE,
}


class GenSessionError(Exception): ...
class InputValidationError(GenSessionError): ...
class ConfigurationError(GenSessionError): ...
class OutputError(GenSessionError): ...


@dataclass(frozen=True)
class CoverageSpec:
    raw: Mapping[str, Any]
    effective_status: str
    # Independent provenance facts — never conflated:
    source_locator_mapped: bool
    source_material_supplied: bool
    source_authenticity_verified: bool
    # Metadata:
    source_locator: Optional[str]
    source_edition: Optional[str]
    source_passage: Optional[str]

    @property
    def id(self) -> str: return str(self.raw["id"])
    @property
    def skill(self) -> str: return str(self.raw["skill"])
    @property
    def skill_category(self) -> str: return str(self.raw["skill_category"])
    @property
    def difficulty(self) -> int: return int(self.raw["difficulty"])
    def dim(self, d: str) -> Any: return self.raw[d]
    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)


def _is_int_not_bool(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


# ------------------------- loaders ----------------------------------------
def _load_dict_file(path: Optional[Path], key: str,
                    allow_list: bool = False,
                    ) -> Tuple[Dict[str, Any], Optional[str]]:
    if path is None:
        return {}, None
    if not path.is_file():
        raise InputValidationError(f"File not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise InputValidationError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise InputValidationError(f"{path}: root must be a mapping.")
    value = raw.get(key, raw)
    result: Dict[str, Any] = {}
    if isinstance(value, dict):
        for cid, info in value.items():
            if not isinstance(cid, str):
                raise InputValidationError(f"{path}: key {cid!r} must be a string.")
            result[cid] = info
    elif isinstance(value, list) and allow_list:
        for entry in value:
            if isinstance(entry, str):
                result[entry] = True
            elif isinstance(entry, dict) and "id" in entry:
                result[str(entry["id"])] = entry
            else:
                raise InputValidationError(
                    f"{path}: list entries must be strings or mappings with 'id'.")
    else:
        raise InputValidationError(
            f"{path}: '{key}' must be a mapping"
            + (" or list." if allow_list else "."))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return result, sha


def load_source_map(path: Optional[Path],) \
        -> Tuple[Dict[str, Dict[str, Any]], Optional[str]]:
    """Returns {cid: {status, locator, edition}}."""
    raw, sha = _load_dict_file(path, "source_map")
    out: Dict[str, Dict[str, Any]] = {}
    for cid, info in raw.items():
        if isinstance(info, str):
            status = info
            locator = edition = None
        elif isinstance(info, dict):
            status = str(info.get("status", "mapped"))
            locator = info.get("locator")
            edition = info.get("edition")
            if locator is not None and not isinstance(locator, str):
                raise InputValidationError(
                    f"Source-map entry {cid!r}: 'locator' must be a string.")
            if edition is not None and not isinstance(edition, str):
                raise InputValidationError(
                    f"Source-map entry {cid!r}: 'edition' must be a string.")
        else:
            raise InputValidationError(
                f"Source-map entry {cid!r} must be a string or mapping.")
        if status not in VALID_LOCATOR_STATUSES:
            raise InputValidationError(
                f"Source-map entry {cid!r}: invalid status {status!r}.")
        out[cid] = {"status": status, "locator": locator, "edition": edition}
    return out, sha


def load_source_material(path: Optional[Path],) \
        -> Tuple[Dict[str, str], Optional[str]]:
    raw, sha = _load_dict_file(path, "source_material", allow_list=True)
    out: Dict[str, str] = {}
    for cid, info in raw.items():
        if isinstance(info, str):
            passage = info
        elif isinstance(info, dict):
            passage = info.get("passage", "")
        elif info is True:
            passage = ""
        else:
            raise InputValidationError(
                f"Source-material entry {cid!r} must be a string or mapping.")
        if isinstance(passage, str) and passage.strip():
            out[cid] = passage
    return out, sha


def load_source_attestation(path: Optional[Path],) \
        -> Tuple[Dict[str, Dict[str, Any]], Optional[str]]:
    """Strict positive-only attestations.

    Accepts:
      - true (bool)
      - "verified" / "true" / "yes" / "attested" / "confirmed" (case-insensitive)
      - dict with status in the positive set
      - dict with attested_by present and no contradicting status

    Rejects (raises InputValidationError):
      - any negative string or dict status ("unverified", "false", etc.)
      - unrecognised strings
      - dicts with neither a valid status nor attested_by
      - any other type
    """
    if path is None:
        return {}, None
    raw, sha = _load_dict_file(path, "source_attestation", allow_list=True)
    out: Dict[str, Dict[str, Any]] = {}
    for cid, info in raw.items():
        if isinstance(info, bool):
            if info:
                out[cid] = {}
            else:
                logger.warning(
                    "Source-attestation entry %r is explicitly false; ignored.",
                    cid)
            continue
        if isinstance(info, str):
            s = info.strip().lower()
            if s in POSITIVE_ATTESTATION_STRINGS:
                out[cid] = {}
            elif s in NEGATIVE_ATTESTATION_STRINGS:
                raise InputValidationError(
                    f"Source-attestation entry {cid!r} explicitly says "
                    f"{info!r}; only positive attestations are accepted.")
            else:
                raise InputValidationError(
                    f"Source-attestation entry {cid!r} has unrecognised "
                    f"value {info!r}.")
            continue
        if isinstance(info, dict):
            status_raw = info.get("status")
            if status_raw is not None:
                s = str(status_raw).strip().lower()
                if s in NEGATIVE_ATTESTATION_STRINGS:
                    raise InputValidationError(
                        f"Source-attestation entry {cid!r} has status "
                        f"{status_raw!r}; only positive attestations are "
                        f"accepted.")
                if s not in POSITIVE_ATTESTATION_STRINGS:
                    raise InputValidationError(
                        f"Source-attestation entry {cid!r} has unrecognised "
                        f"status {status_raw!r}.")
            elif "attested_by" not in info:
                raise InputValidationError(
                    f"Source-attestation entry {cid!r} has neither a valid "
                    f"'status' nor an 'attested_by' field; positive "
                    f"attestation cannot be inferred.")
            meta: Dict[str, Any] = {
                "attested_by": info.get("attested_by"),
                "date": info.get("date"),
                "locator": info.get("locator"),
                "edition": info.get("edition"),
            }
            out[cid] = meta
            continue
        raise InputValidationError(
            f"Source-attestation entry {cid!r} has unsupported type "
            f"{type(info).__name__}.")
    return out, sha


def _classify(
    matrix_status: str,
    map_entry: Optional[Mapping[str, Any]],
    has_material: bool,
    has_attestation: bool,
) -> Tuple[str, bool, Optional[str], Optional[str]]:
    """Returns (effective, locator_mapped, locator, edition)."""
    if map_entry:
        override_status = str(map_entry.get("status", "mapped"))
        locator = map_entry.get("locator")
        edition = map_entry.get("edition")
    else:
        override_status = None
        locator = edition = None

    effective_raw = override_status if override_status else matrix_status

    if effective_raw == "not_applicable":
        return EFFECTIVE_NOT_APPLICABLE, False, locator, edition
    if effective_raw != "mapped":
        return EFFECTIVE_PENDING_MAPPING, False, locator, edition
    # mapped
    if not has_material:
        return EFFECTIVE_PENDING_MATERIAL, True, locator, edition
    if not has_attestation:
        return EFFECTIVE_PENDING_ATTESTATION, True, locator, edition
    return EFFECTIVE_VERIFIED, True, locator, edition


def load_coverage_matrix(
    path: Path,
    source_map: Mapping[str, Mapping[str, Any]],
    source_material: Mapping[str, str],
    source_attestation: Mapping[str, Mapping[str, Any]],
) -> Tuple[Dict[str, Any], List[CoverageSpec]]:
    if not path.is_file():
        raise InputValidationError(f"Input file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise InputValidationError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict) or "coverage" not in data:
        raise InputValidationError("YAML must contain a 'coverage' key.")
    raw = data["coverage"]
    if not isinstance(raw, list) or not raw:
        raise InputValidationError("'coverage' must be a non-empty list.")

    specs: List[CoverageSpec] = []
    seen: Set[str] = set()
    for idx, item in enumerate(raw):
        loc = f"coverage entry #{idx + 1}"
        if not isinstance(item, dict):
            raise InputValidationError(f"{loc}: not a mapping.")
        for key in TINY_POPPY_REQUIRED_FIELDS:
            if key not in item:
                raise InputValidationError(f"{loc}: missing field {key!r}.")
        for key in TINY_POPPY_REQUIRED_STRING_FIELDS:
            v = item[key]
            if not isinstance(v, str) or not v.strip():
                raise InputValidationError(
                    f"{loc}: field {key!r} must be non-empty string.")
        if not _is_int_not_bool(item["difficulty"]) or not 1 <= item["difficulty"] <= 4:
            raise InputValidationError(f"{loc}: difficulty must be int in [1,4].")
        if not isinstance(item["source_reference_required"], bool):
            raise InputValidationError(
                f"{loc}: source_reference_required must be bool.")
        if not isinstance(item["supporting_sources_allowed"], list):
            raise InputValidationError(
                f"{loc}: supporting_sources_allowed must be a list.")
        for j, src in enumerate(item["supporting_sources_allowed"]):
            if not isinstance(src, str):
                raise InputValidationError(
                    f"{loc}: supporting_sources_allowed[{j}] must be str.")
        if item["source_locator_status"] not in VALID_LOCATOR_STATUSES:
            raise InputValidationError(f"{loc}: source_locator_status invalid.")
        if item["skill_level"] not in VALID_SKILL_LEVELS:
            raise InputValidationError(f"{loc}: skill_level invalid.")
        if item["priority"] not in VALID_PRIORITIES:
            raise InputValidationError(f"{loc}: priority invalid.")
        sid = item["id"]
        if sid in seen:
            raise InputValidationError(f"{loc}: duplicate id {sid!r}.")
        seen.add(sid)

        has_mat = sid in source_material
        has_att = sid in source_attestation
        effective, mapped, loc_text, ed_text = _classify(
            item["source_locator_status"], source_map.get(sid),
            has_mat, has_att)

        # Fix B: authenticity flag derives from effective status — so it can
        # never be True while effective status is anything but verified.
        authenticity_verified = (effective == EFFECTIVE_VERIFIED)

        specs.append(CoverageSpec(
            raw=dict(item),
            effective_status=effective,
            source_locator_mapped=mapped,
            source_material_supplied=has_mat,
            source_authenticity_verified=authenticity_verified,
            source_locator=loc_text,
            source_edition=ed_text,
            source_passage=source_material.get(sid),
        ))

    _validate_unknown_ids(specs, source_map, source_material,
                          source_attestation)
    return data, specs


def _validate_unknown_ids(
    specs: Sequence[CoverageSpec],
    source_map: Mapping[str, Any],
    source_material: Mapping[str, Any],
    source_attestation: Mapping[str, Any],
) -> None:
    known = {s.id for s in specs}
    for label, refs in [
        ("Source-map", set(source_map)),
        ("Source-material", set(source_material)),
        ("Source-attestation", set(source_attestation)),
    ]:
        unknown = refs - known
        if unknown:
            raise InputValidationError(
                f"{label} references {len(unknown)} unknown coverage id(s): "
                f"{sorted(unknown)[:5]}{'…' if len(unknown) > 5 else ''}.")


def _assert_known(kind: str, value: str, row_id: str) -> None:
    defs = ALL_DEFINITIONS.get(kind)
    if defs is None or value in defs:
        return
    raise InputValidationError(
        f"coverage {row_id!r}: {kind} {value!r} has no definition.")


def validate_tiny_poppy_specs(specs: List[CoverageSpec],
                              schema_version: Optional[str]) -> None:
    if schema_version is not None and schema_version != "tiny-poppy-cm-v1":
        raise InputValidationError(
            f"Detected Tiny Poppy but schema_version={schema_version!r}.")
    for s in specs:
        loc = f"coverage {s.id!r}"
        if not TINY_POPPY_ID_PATTERN.match(s.id):
            raise InputValidationError(f"{loc}: id does not match TP-CM-NNNNNN.")
        if not TINY_POPPY_SKILL_PATTERN.match(s.skill):
            raise InputValidationError(f"{loc}: skill does not match TP-XX-NNN.")
        if s.raw["skill_category"] not in TINY_POPPY_SKILL_CATEGORIES:
            raise InputValidationError(f"{loc}: unknown skill_category.")
        if s.raw["primary_source"] != TINY_POPPY_PRIMARY_SOURCE:
            raise InputValidationError(f"{loc}: primary_source invalid.")
        if s.raw["source_policy"] not in VALID_SOURCE_POLICIES:
            raise InputValidationError(f"{loc}: source_policy invalid.")
        cat = s.raw["skill_category"]
        policy = s.raw["source_policy"]
        supp = s.raw["supporting_sources_allowed"]
        if cat == "contextual_reference":
            if policy != "primary_with_supporting_context":
                raise InputValidationError(f"{loc}: contextual_reference requires primary_with_supporting_context.")
            if not supp:
                raise InputValidationError(f"{loc}: contextual_reference must list sources.")
            extra = set(supp) - set(TINY_POPPY_SUPPORTING)
            if extra:
                raise InputValidationError(f"{loc}: unsupported source(s) {sorted(extra)}.")
        else:
            if policy != "primary_only":
                raise InputValidationError(f"{loc}: non-contextual skill requires primary_only.")
            if supp:
                raise InputValidationError(f"{loc}: non-contextual skill must list no sources.")
        if s.effective_status not in ALL_EFFECTIVE:
            raise InputValidationError(f"{loc}: effective_status invalid.")
        # Fix B consistency check: authenticity can only be True when verified.
        if s.source_authenticity_verified and s.effective_status != EFFECTIVE_VERIFIED:
            raise InputValidationError(
                f"{loc}: source_authenticity_verified=True but effective_status="
                f"{s.effective_status!r}; these are inconsistent.")
        for kind in ALL_DEFINITIONS:
            _assert_known(kind, str(s.raw[kind]), s.id)


# ------------------------- balancing --------------------------------------
def _global_counts(specs: Sequence[CoverageSpec]) -> Dict[str, Counter]:
    g: Dict[str, Counter] = {d: Counter() for d in BALANCE_DIMENSIONS}
    for s in specs:
        for d in BALANCE_DIMENSIONS:
            g[d][str(s.dim(d))] += 1
    return g


def _per_session_targets(
    global_c: Mapping[str, Counter], sizes: Sequence[int], total: int,
) -> List[Dict[Tuple[str, str], float]]:
    return [
        {(d, v): size * c / total
         for d in BALANCE_DIMENSIONS for v, c in global_c[d].items()}
        for size in sizes
    ]


def _greedy_marginal_l1(specs: Sequence[CoverageSpec],
                        session_size: int, seed: int) -> List[CoverageSpec]:
    rng = random.Random(seed)
    n = len(specs)
    spec_dims = [{d: str(s.dim(d)) for d in BALANCE_DIMENSIONS} for s in specs]
    global_c = _global_counts(specs)
    remaining: Set[int] = set(range(n))
    num_sessions = (n + session_size - 1) // session_size
    ordered: List[int] = []
    for _ in range(num_sessions):
        size = min(session_size, len(remaining))
        if size == 0:
            break
        sess_c: Dict[str, Counter] = {d: Counter() for d in BALANCE_DIMENSIONS}
        target: Dict[Tuple[str, str], float] = {
            (d, v): size * c / n
            for d in BALANCE_DIMENSIONS for v, c in global_c[d].items()
        }
        chosen: List[int] = []
        for _slot in range(size):
            best_i: Optional[int] = None
            best_cost = 0.0
            best_tie = -1.0
            for i in remaining:
                sd = spec_dims[i]
                cost = 0.0
                for d in BALANCE_DIMENSIONS:
                    v = sd[d]
                    old = sess_c[d][v] - target[(d, v)]
                    cost += abs(old + 1.0) - abs(old)
                tie = rng.random()
                if best_i is None or cost < best_cost or (
                        cost == best_cost and tie > best_tie):
                    best_cost = cost; best_tie = tie; best_i = i
            assert best_i is not None
            chosen.append(best_i)
            remaining.discard(best_i)
            for d in BALANCE_DIMENSIONS:
                sess_c[d][spec_dims[best_i][d]] += 1
        ordered.extend(chosen)
    return [specs[i] for i in ordered]


def split_into_sessions(ordered: Sequence[CoverageSpec],
                        session_size: int) -> List[List[CoverageSpec]]:
    if session_size <= 0:
        raise ConfigurationError(f"session_size must be positive.")
    return [list(ordered[i:i + session_size])
            for i in range(0, len(ordered), session_size)]


def _build_session_counts(
    sessions: Sequence[Sequence[CoverageSpec]],
) -> List[Dict[str, Counter]]:
    return [
        {d: Counter(str(s.dim(d)) for s in sess) for d in BALANCE_DIMENSIONS}
        for sess in sessions
    ]


def _swap_delta(
    a: CoverageSpec, b: CoverageSpec,
    counts_a: Mapping[str, Counter], counts_b: Mapping[str, Counter],
    target_a: Mapping[Tuple[str, str], float],
    target_b: Mapping[Tuple[str, str], float],
) -> float:
    if a is b:
        return 0.0
    delta = 0.0
    for d in BALANCE_DIMENSIONS:
        va, vb = str(a.dim(d)), str(b.dim(d))
        if va == vb:
            continue
        ta_va = target_a.get((d, va), 0.0); ta_vb = target_a.get((d, vb), 0.0)
        ca_va = counts_a[d].get(va, 0); ca_vb = counts_a[d].get(vb, 0)
        old_a = abs(ca_va - ta_va) + abs(ca_vb - ta_vb)
        new_a = abs(ca_va - 1 - ta_va) + abs(ca_vb + 1 - ta_vb)
        tb_va = target_b.get((d, va), 0.0); tb_vb = target_b.get((d, vb), 0.0)
        cb_va = counts_b[d].get(va, 0); cb_vb = counts_b[d].get(vb, 0)
        old_b = abs(cb_va - tb_va) + abs(cb_vb - tb_vb)
        new_b = abs(cb_va + 1 - tb_va) + abs(cb_vb - 1 - tb_vb)
        delta += (new_a - old_a) + (new_b - old_b)
    return delta


def _apply_swap(
    sessions: List[List[CoverageSpec]],
    counts: List[Dict[str, Counter]],
    i: int, ai: int, j: int, bi: int,
) -> None:
    a = sessions[i][ai]; b = sessions[j][bi]
    sessions[i][ai], sessions[j][bi] = b, a
    for d in BALANCE_DIMENSIONS:
        va, vb = str(a.dim(d)), str(b.dim(d))
        if va == vb:
            continue
        counts[i][d][va] -= 1
        counts[i][d][vb] += 1
        counts[j][d][vb] -= 1
        counts[j][d][va] += 1


def _swap_optimise(
    sessions: List[List[CoverageSpec]],
    global_c: Mapping[str, Counter],
    max_iters: int,
) -> List[List[CoverageSpec]]:
    """Fix D: enumerate over/under across ALL values per dimension, and
    allow the under-session to displace any row that isn't the over-value."""
    if max_iters <= 0 or len(sessions) < 2:
        return sessions
    total = sum(len(s) for s in sessions)
    targets = _per_session_targets(
        global_c, [len(s) for s in sessions], total)
    counts = _build_session_counts(sessions)
    for _ in range(max_iters):
        improved_any = False
        for dim in BALANCE_DIMENSIONS:
            all_values = list(global_c[dim].keys())
            if len(all_values) < 2:
                continue
            over: List[Tuple[float, int, str]] = []
            under: List[Tuple[float, int, str]] = []
            for i, c in enumerate(counts):
                for v in all_values:
                    count = c[dim].get(v, 0)         # FIX: absent values = 0
                    target = targets[i].get((dim, v), 0.0)
                    dev = count - target
                    if dev > 0.5:
                        over.append((dev, i, v))
                    elif dev < -0.5:
                        under.append((dev, i, v))
            if not over or not under:
                continue
            over.sort(reverse=True)
            under.sort()
            for _over_dev, oi, ov in over[:3]:
                for _under_dev, ui, _uv in under[:3]:
                    if oi == ui:
                        continue
                    best_swap: Optional[Tuple[int, int]] = None
                    best_delta = 0.0
                    for ai, a in enumerate(sessions[oi]):
                        if str(a.dim(dim)) != ov:
                            continue
                        # FIX: displace ANY row in the under-session except
                        # a row that is already the over-value (which would
                        # cancel the improvement we just made).
                        for bi, b in enumerate(sessions[ui]):
                            if str(b.dim(dim)) == ov:
                                continue
                            delta = _swap_delta(
                                a, b, counts[oi], counts[ui],
                                targets[oi], targets[ui])
                            if delta < best_delta:
                                best_delta = delta
                                best_swap = (ai, bi)
                    if best_swap is not None:
                        _apply_swap(sessions, counts, oi, best_swap[0],
                                    ui, best_swap[1])
                        improved_any = True
        if not improved_any:
            break
    return sessions


def balanced_order(specs: Sequence[CoverageSpec], session_size: int,
                   seed: int,
                   swap_iters: int = DEFAULT_BALANCING_ITERATIONS,
                   ) -> List[CoverageSpec]:
    ordered = _greedy_marginal_l1(specs, session_size, seed)
    sessions = split_into_sessions(ordered, session_size)
    sessions = _swap_optimise(sessions, _global_counts(specs), swap_iters)
    return [s for sess in sessions for s in sess]


# ------------------------- distribution quality ---------------------------
def compute_distribution_quality(
    sessions: Sequence[Sequence[CoverageSpec]],
) -> Dict[str, Dict[str, Any]]:
    quality: Dict[str, Dict[str, Any]] = {}
    if not sessions:
        return quality
    num_sessions = len(sessions)
    total = sum(len(s) for s in sessions)
    for dim in BALANCE_DIMENSIONS:
        global_c: Counter = Counter()
        for sess in sessions:
            for s in sess:
                global_c[str(s.dim(dim))] += 1
        if not global_c:
            continue
        per_value: Dict[str, Dict[str, Any]] = {}
        all_devs: List[float] = []
        worst_dev = -1.0; worst_value = ""
        for v in sorted(global_c):
            gc = global_c[v]
            target = gc / num_sessions
            counts = [
                sum(1 for s in sess if str(s.dim(dim)) == v)
                for sess in sessions
            ]
            max_dev = max(abs(c - target) for c in counts)
            mean_dev = sum(abs(c - target) for c in counts) / num_sessions
            per_value[v] = {
                "global_count": gc,
                "target_per_session": round(target, 3),
                "min_session_count": min(counts),
                "max_session_count": max(counts),
                "max_abs_deviation": round(max_dev, 3),
                "mean_abs_deviation": round(mean_dev, 3),
            }
            all_devs.extend(abs(c - target) for c in counts)
            if max_dev > worst_dev:
                worst_dev = max_dev; worst_value = v
        quality[dim] = {
            "num_values": len(global_c),
            "num_sessions": num_sessions,
            "total_rows": total,
            "max_abs_deviation": round(max(all_devs), 3),
            "mean_abs_deviation": round(sum(all_devs) / len(all_devs), 3),
            "worst_value": worst_value,
            "per_value": per_value,
        }
    return quality


# ------------------------- prompt construction ----------------------------
def _format_value(v: Any) -> str:
    if isinstance(v, list):
        return "[" + ", ".join(str(x) for x in v) + "]" if v else "[]"
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    return str(v)


def _format_spec_block(spec: CoverageSpec) -> str:
    """FIX C: inject the actual passage text with locator + provenance."""
    lines = ["----------------------------------------------------"]
    for k, v in spec.raw.items():
        lines.append(f"{k}: {_format_value(v)}")
    lines.append(f"_effective_status: {spec.effective_status}")
    lines.append(f"_source_locator_mapped: {spec.source_locator_mapped}")
    if spec.source_locator:
        lines.append(f"_source_locator: {spec.source_locator}")
    if spec.source_edition:
        lines.append(f"_source_edition: {spec.source_edition}")
    lines.append(f"_source_material_supplied: {spec.source_material_supplied}")
    lines.append(f"_source_authenticity_verified: {spec.source_authenticity_verified}")
    if spec.source_passage:
        lines.append("_supplied_source_passage: |")
        for para_line in spec.source_passage.splitlines() or [""]:
            lines.append(f"  {para_line}")
        lines.append(
            "_supplied_source_passage_note: This is the material supplied for "
            "this row. Use it for the example's context; do not paraphrase or "
            "substitute.")
    lines.append("----------------------------------------------------\n")
    return "\n".join(lines)


def _defs_for_chunk(chunk: Sequence[CoverageSpec]) -> Dict[str, List[str]]:
    used: Dict[str, Set[str]] = {k: set() for k in ALL_DEFINITIONS}
    for s in chunk:
        for k in ALL_DEFINITIONS:
            used[k].add(str(s.raw[k]))
    return {k: sorted(v) for k, v in used.items()}


def _render_definitions_section(chunk: Sequence[CoverageSpec]) -> str:
    used = _defs_for_chunk(chunk)
    out: List[str] = ["## 4. VOCABULARY DEFINITIONS (values used this session)\n\n"]
    for kind in ALL_DEFINITIONS:
        values = used[kind]
        if not values:
            continue
        out.append(f"### {kind}\n")
        for v in values:
            d = ALL_DEFINITIONS[kind].get(v)
            if d is None:
                out.append(f"- `{v}` — **MISSING DEFINITION**\n")
            elif isinstance(d, dict):
                out.append(f"- `{v}` — {d['meaning']}\n")
                out.append(f"  - Evidence: {d['evidence']}\n")
                out.append(f"  - Passages required: {d['requires']}\n")
                out.append(f"  - Context permitted: {d['context']}\n")
                out.append(f"  - Inference allowed: {d['inference']}\n")
            else:
                out.append(f"- `{v}` — {d}\n")
        out.append("\n")
    return "".join(out)


def _status_counts(chunk: Sequence[CoverageSpec]) -> Dict[str, int]:
    c = Counter(s.effective_status for s in chunk)
    return {state: c.get(state, 0) for state in ALL_EFFECTIVE}


def _expected_session_lines(counts: Mapping[str, int], variants: int,
                            mode: str) -> Tuple[int, int, int]:
    na = counts[EFFECTIVE_NOT_APPLICABLE]
    if mode == "strict":
        real = counts[EFFECTIVE_VERIFIED] * variants
        awaiting = (counts[EFFECTIVE_PENDING_ATTESTATION]
                    + counts[EFFECTIVE_PENDING_MATERIAL]
                    + counts[EFFECTIVE_PENDING_MAPPING])
    else:
        real = (counts[EFFECTIVE_VERIFIED]
                + counts[EFFECTIVE_PENDING_ATTESTATION]
                + counts[EFFECTIVE_PENDING_MATERIAL]
                + counts[EFFECTIVE_PENDING_MAPPING]) * variants
        awaiting = 0
    return real, awaiting, na


def _readiness_section(chunk: Sequence[CoverageSpec], mode: str,
                       variants: int) -> str:
    counts = _status_counts(chunk)
    real, awaiting, na = _expected_session_lines(counts, variants, mode)
    total_lines = real + awaiting + na
    out = ["## 5. SOURCE READINESS STATUS\n\n"]
    out.append(f"- Mode: **{mode}**\n")
    out.append(f"- Variants per real example: {variants}\n\n")
    out.append("| Effective status | Rows | Lines |\n|---|---|---|\n")
    if mode == "strict":
        out.append(f"| verified_source | {counts[EFFECTIVE_VERIFIED]} | "
                   f"{counts[EFFECTIVE_VERIFIED] * variants} real |\n")
        for state in (EFFECTIVE_PENDING_ATTESTATION,
                      EFFECTIVE_PENDING_MATERIAL, EFFECTIVE_PENDING_MAPPING):
            out.append(f"| {state} | {counts[state]} | {counts[state]} sentinel |\n")
    else:
        for state in (EFFECTIVE_VERIFIED, EFFECTIVE_PENDING_ATTESTATION,
                      EFFECTIVE_PENDING_MATERIAL, EFFECTIVE_PENDING_MAPPING):
            out.append(f"| {state} | {counts[state]} | "
                       f"{counts[state] * variants} provisional |\n")
    out.append(f"| not_applicable | {counts[EFFECTIVE_NOT_APPLICABLE]} | "
               f"{counts[EFFECTIVE_NOT_APPLICABLE]} sentinel |\n")
    out.append(f"\n**Expected total lines: {total_lines}** "
               f"({real} real + {awaiting} awaiting + {na} NA)\n\n")

    if mode == "strict":
        out.append(
            "### STRICT MODE INSTRUCTIONS\n\n"
            "- **verified_source** rows → " + str(variants) + " real example(s). "
            "`provenance.source_status: \"verified_source\"`.\n"
            "- **pending_*** rows → 1 sentinel:\n\n"
            "```\n"
            '{"status": "awaiting_source_material", '
            '"coverage_id": "<id>", "reason": "<effective_status>"}\n'
            "```\n\n"
            "- **not_applicable** rows → 1 sentinel:\n\n"
            "```\n"
            '{"status": "not_applicable", "coverage_id": "<id>", '
            '"reason": "source scope marked not_applicable"}\n'
            "```\n\n"
            "- Variants apply only to verified_source rows.\n"
            "- For every verified row, the supplied passage (`_supplied_source_"
            "passage`) IS the source material. Do not invent, paraphrase or "
            "reconstruct.\n"
            "- Set `provenance.source_material_supplied` and "
            "`provenance.source_authenticity_verified` from the row's flags.\n\n")
    else:
        out.append(
            "### PROVISIONAL MODE INSTRUCTIONS\n\n"
            "- **verified_source** rows → " + str(variants) + " real example(s), "
            "`provenance.source_status: \"verified_source\"`.\n"
            "- **pending_*** rows → " + str(variants) + " provisional example(s), "
            "`provenance.source_status: \"provisional_awaiting_verification\"`.\n"
            "- **not_applicable** rows → 1 sentinel.\n\n"
            "- When a passage is supplied (`_supplied_source_passage`), prefer it. "
            "Do not invent a substitute passage.\n"
            "- Never fabricate chapter, page or passage locators.\n\n")
    return "".join(out)


def _example_jsonl_template() -> str:
    template = {
        "id": "<example_id>",
        "coverage_id": "<exact coverage id>",
        "skill_id": "<exact skill>",
        "instruction": "<task instruction>",
        "context": "<source material appropriate to input_type>",
        "response": "<expected response appropriate to output_type>",
        "metadata": "<corresponding coverage row, verbatim, except id/skill>",
        "provenance": {
            "source_status": "<verified_source | provisional_awaiting_verification>",
            "source_material_supplied": "<true | false>",
            "source_authenticity_verified": "<true | false>",
        },
    }
    return json.dumps(template, indent=2, ensure_ascii=False)


def build_prompt(
    chunk: Sequence[CoverageSpec], session_num: int, total_sessions: int,
    variants: int, mode: str,
) -> str:
    counts = _status_counts(chunk)
    real, awaiting, na = _expected_session_lines(counts, variants, mode)
    total_lines = real + awaiting + na
    out: List[str] = []
    out.append(
        f"=== TINY POPPY — SESSION {session_num} OF {total_sessions} ===\n"
        f"Coverage rows: {len(chunk)} ({chunk[0].id} … {chunk[-1].id})\n"
        f"Mode: {mode}\n"
        f"Effective statuses: verified={counts[EFFECTIVE_VERIFIED]}, "
        f"pending_attestation={counts[EFFECTIVE_PENDING_ATTESTATION]}, "
        f"pending_material={counts[EFFECTIVE_PENDING_MATERIAL]}, "
        f"pending_mapping={counts[EFFECTIVE_PENDING_MAPPING]}, "
        f"na={counts[EFFECTIVE_NOT_APPLICABLE]}\n"
        f"Expected JSONL lines: {real} real + {awaiting} awaiting + {na} NA "
        f"= {total_lines}\n\n")
    out.append("## 1. ROLE AND PROJECT IDENTITY\n"
               "You are generating canonical curated training examples for "
               "Tiny Poppy, a source-grounded knowledge model.\n\n")
    out.append("## 2. PRIMARY AND SUPPORTING KNOWLEDGE DOMAINS\n"
               "Primary: Autobiography of a Yogi. Supporting: Bhagavad Gita, "
               "Upanishads, Kriya Yoga tradition (context only).\n\n")
    if variants > 1:
        obj = (f"Generate {variants} genuinely-distinct variant(s) per "
               "verified row. Variants must differ in source passage, "
               "reasoning path, question framing and response structure.")
    else:
        obj = "Generate exactly 1 example per verified row."
    out.append(f"## 3. GENERATION OBJECTIVE\n{obj}\n"
               f"Total expected JSONL lines: {total_lines}.\n\n")
    out.append(_render_definitions_section(chunk))
    out.append(_readiness_section(chunk, mode, variants))
    out.append("## 6. COVERAGE SPECIFICATIONS\n"
               "Each `_effective_status` / `_source_*` line is guidance for you, "
               "not a metadata field. The `_supplied_source_passage` is the "
               "actual material supplied for that row. Metadata for an example "
               "must reproduce the originating row verbatim except id/skill.\n\n")
    for spec in chunk:
        out.append(_format_spec_block(spec) + "\n")
    out.append("## 7. PER-EXAMPLE REQUIREMENTS\n"
               "- Satisfy coverage_goal, input_type, output_type, "
               "question_form, answer_form, scenario, difficulty, source_scope.\n"
               "- For verified rows use `_supplied_source_passage` as context.\n"
               "- Never fabricate a source locator.\n\n")
    out.append("## 8. METADATA CONTRACT\n"
               "Metadata reproduces every coverage-row field verbatim except "
               "id/skill.\n\n")
    out.append("## 9. JSONL OUTPUT CONTRACT\n"
               "- One JSON object per line. No fences. No commentary.\n"
               "- Every line parses as valid JSON.\n"
               "- Stop after the final object.\n\n"
               f"Schema (fill placeholders; do not copy matrix values):\n"
               f"{_example_jsonl_template()}\n\n")
    out.append("## 10. QUALITY CONTROL\n"
               "- No duplicate instruction/context/response.\n"
               "- No placeholder text, no fabricated locators, no enterprise "
               "scenarios.\n"
               "- Strict: pending rows produce the sentinel only.\n\n")
    out.append(f"## 11. FINAL VERIFICATION CHECKLIST\n"
               f"- [ ] Total JSONL lines = {total_lines}.\n"
               f"- [ ] Real = {real}; awaiting = {awaiting}; NA = {na}.\n"
               "- [ ] Every JSON line parses.\n"
               "- [ ] Only JSONL returned.\n\n"
               "=== END OF SESSION ===\nReturn ONLY the JSONL output now.\n")
    return "".join(out)


# ------------------------- filesystem -------------------------------------
def _sha256_bytes(data: bytes) -> str: return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _write_text(path: Path, content: str) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(content)


def _write_yaml(path: Path, data: Mapping[str, Any]) -> None:
    class _NoAlias(yaml.SafeDumper):
        def ignore_aliases(self, _): return True
    _write_text(path, yaml.dump(dict(data), Dumper=_NoAlias, sort_keys=False,
                                allow_unicode=True, width=120,
                                default_flow_style=False))


def _write_json(path: Path, data: Any) -> None:
    _write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def staged_commit(output_dir: Path, staging_dir: Path,
                  filenames: Sequence[str]) -> None:
    """Transactional commit that preserves backups if rollback is incomplete."""
    backup_dir = output_dir / f".backup_{uuid.uuid4().hex[:8]}"
    moved_to_backup: List[str] = []
    committed: List[str] = []
    restoration_failures: List[Tuple[str, str]] = []
    try:
        backup_dir.mkdir()
        for fn in filenames:
            target = output_dir / fn
            if target.exists():
                os.replace(target, backup_dir / fn)
                moved_to_backup.append(fn)
        for fn in filenames:
            os.replace(staging_dir / fn, output_dir / fn)
            committed.append(fn)
        shutil.rmtree(backup_dir, ignore_errors=True)
    except BaseException as commit_exc:
        for fn in committed:
            target = output_dir / fn
            if target.exists():
                try: target.unlink()
                except OSError as exc:
                    logger.error("rollback: cannot remove %s: %s", target, exc)
        for fn in moved_to_backup:
            src = backup_dir / fn; dst = output_dir / fn
            if src.exists():
                try:
                    os.replace(src, dst)
                except OSError as exc:
                    restoration_failures.append((fn, str(exc)))
                    logger.error("rollback: cannot restore %s: %s", fn, exc)
        if restoration_failures:
            logger.error(
                "ROLLBACK INCOMPLETE — %d file(s) could not be restored. "
                "BACKUP PRESERVED AT %s. Failures: %s",
                len(restoration_failures), backup_dir,
                [f[0] for f in restoration_failures])
            raise OutputError(
                f"Rollback incomplete. {len(restoration_failures)} original "
                f"file(s) preserved at {backup_dir}. Could not restore: "
                f"{[f[0] for f in restoration_failures]}.") from commit_exc
        shutil.rmtree(backup_dir, ignore_errors=True)
        raise


# ------------------------- verification -----------------------------------
REQUIRED_SECTIONS = (
    "ROLE AND PROJECT IDENTITY", "PRIMARY AND SUPPORTING KNOWLEDGE DOMAINS",
    "GENERATION OBJECTIVE", "VOCABULARY DEFINITIONS",
    "SOURCE READINESS STATUS", "COVERAGE SPECIFICATIONS",
    "PER-EXAMPLE REQUIREMENTS", "METADATA CONTRACT",
    "JSONL OUTPUT CONTRACT", "QUALITY CONTROL", "FINAL VERIFICATION",
)


def verify_plan(
    sessions: Sequence[Sequence[CoverageSpec]],
    prompts: Sequence[str], expected_total_specs: int,
    expected_ids: Set[str], session_size: int,
) -> None:
    seen: Set[str] = set()
    total = 0
    for i, chunk in enumerate(sessions):
        if not prompts[i]:
            raise OutputError(f"Session {i + 1}: empty prompt.")
        if len(chunk) > session_size:
            raise OutputError(f"Session {i + 1}: exceeds size.")
        for spec in chunk:
            if spec.id in seen:
                raise OutputError(f"Duplicate id {spec.id!r}.")
            seen.add(spec.id); total += 1
            if spec.id not in prompts[i]:
                raise OutputError(f"Session {i + 1}: missing {spec.id!r}.")
        for marker in REQUIRED_SECTIONS:
            if marker not in prompts[i]:
                raise OutputError(f"Session {i + 1}: missing {marker!r}.")
    if total != expected_total_specs:
        raise OutputError(f"Total {total} != {expected_total_specs}.")
    if seen != expected_ids:
        raise OutputError("Coverage id mismatch.")


def verify_written_files(
    output_dir: Path, sessions: Sequence[Sequence[CoverageSpec]],
    prompts: Sequence[str], filenames: Sequence[str],
) -> Dict[str, str]:
    sums: Dict[str, str] = {}
    for chunk, prompt, fn in zip(sessions, prompts, filenames):
        path = output_dir / fn
        if not path.is_file():
            raise OutputError(f"verify: missing {path}.")
        data = path.read_bytes()
        if not data:
            raise OutputError(f"verify: empty {path}.")
        try:
            on_disk = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise OutputError(f"verify: {path} not UTF-8: {exc}") from exc
        if on_disk != prompt:
            raise OutputError(f"verify: {path} differs.")
        for spec in chunk:
            if spec.id not in on_disk:
                raise OutputError(f"verify: {path} missing {spec.id!r}.")
        for marker in REQUIRED_SECTIONS:
            if marker not in on_disk:
                raise OutputError(f"verify: {path} missing {marker!r}.")
        sums[fn] = _sha256_bytes(data)
    return sums


# ------------------------- manifest ---------------------------------------
def _dist(values: Iterable[Any]) -> Dict[str, int]:
    d: Dict[str, int] = {}
    for v in values:
        d[str(v)] = d.get(str(v), 0) + 1
    return dict(sorted(d.items(), key=lambda kv: (-kv[1], kv[0])))


def _session_stats(chunk: Sequence[CoverageSpec]) -> Dict[str, Any]:
    return {
        "coverage_ids": [s.id for s in chunk],
        "effective_statuses": _dist(s.effective_status for s in chunk),
        **{f"{d}_dist": _dist(s.dim(d) for s in chunk)
           for d in BALANCE_DIMENSIONS},
    }


def _expected_totals(specs: Sequence[CoverageSpec], variants: int,
                     mode: str) -> Dict[str, int]:
    c = Counter(s.effective_status for s in specs)
    verified = c.get(EFFECTIVE_VERIFIED, 0)
    pending_attest = c.get(EFFECTIVE_PENDING_ATTESTATION, 0)
    pending_mat = c.get(EFFECTIVE_PENDING_MATERIAL, 0)
    pending_map = c.get(EFFECTIVE_PENDING_MAPPING, 0)
    na = c.get(EFFECTIVE_NOT_APPLICABLE, 0)
    material_supplied = sum(1 for s in specs if s.source_material_supplied)
    authenticity_verified = sum(1 for s in specs
                                if s.source_authenticity_verified)
    if mode == "strict":
        real = verified * variants
        sent_awaiting = pending_attest + pending_mat + pending_map
    else:
        real = (verified + pending_attest + pending_mat + pending_map) * variants
        sent_awaiting = 0
    return {
        "verified_source_rows": verified,
        "pending_source_attestation_rows": pending_attest,
        "pending_source_material_rows": pending_mat,
        "pending_source_mapping_rows": pending_map,
        "not_applicable_rows": na,
        "source_material_supplied_rows": material_supplied,
        "source_authenticity_verified_rows": authenticity_verified,
        "real_examples": real,
        "sentinel_awaiting_material": sent_awaiting,
        "sentinel_not_applicable": na,
        "total_jsonl_lines": real + sent_awaiting + na,
    }


def build_manifest(
    *, input_path: Path, input_sha: str, schema_version: Optional[str],
    detection_evidence: List[str], seed: int, session_size: int,
    variants: int, mode: str, sessions: List[List[CoverageSpec]],
    filenames: List[str], session_sha: Dict[str, str],
    source_map_path: Optional[Path], source_map_sha: Optional[str],
    source_material_path: Optional[Path], source_material_sha: Optional[str],
    source_attestation_path: Optional[Path],
    source_attestation_sha: Optional[str],
    attested_count: int, attested_ids: List[str],
    expected_totals: Dict[str, int],
    distribution_quality: Dict[str, Dict[str, Any]],
    provenance_index: Dict[str, List[str]],
    balancing_iterations: int,
) -> Dict[str, Any]:
    return {
        "generator": "gen_session.py",
        "generator_version": GENERATOR_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input": {
            "filename": input_path.name, "path": str(input_path),
            "sha256": input_sha,
            "schema_version": schema_version or "unknown",
        },
        "source_map": (
            {"filename": source_map_path.name, "path": str(source_map_path),
             "sha256": source_map_sha} if source_map_path else None),
        "source_material": (
            {"filename": source_material_path.name,
             "path": str(source_material_path),
             "sha256": source_material_sha} if source_material_path else None),
        "source_attestation": (
            {"filename": source_attestation_path.name,
             "path": str(source_attestation_path),
             "sha256": source_attestation_sha,
             "attested_count": attested_count,
             "attested_ids": attested_ids}
            if source_attestation_path else None),
        "source_verification_model": {
            "three_independent_facts": [
                "source_locator_mapped — a locator is known (matrix status or "
                "--source-map).",
                "source_material_supplied — an actual passage was supplied "
                "via --source-material.",
                "source_authenticity_verified — the operator positively "
                "attested authenticity (--source-attestation) AND the above "
                "two conditions hold.",
            ],
            "note": (
                "The generator cannot algorithmically verify that a supplied "
                "passage is authentic to Autobiography of a Yogi. A row reaches "
                "verified_source only when all three conditions hold. Supplied "
                "material alone is recorded as pending_source_attestation."),
        },
        "project_context": {
            "name": "tiny_poppy",
            "detection_evidence": detection_evidence,
            "primary_source": TINY_POPPY_PRIMARY_SOURCE,
            "supporting_sources": list(TINY_POPPY_SUPPORTING),
        },
        "parameters": {
            "seed": seed, "session_size": session_size,
            "variants": variants, "source_readiness": mode,
            "balancing_iterations": balancing_iterations,
        },
        "expected": expected_totals,
        "provenance_index": provenance_index,
        "distribution_quality": distribution_quality,
        "sessions": [
            {"session_number": i + 1, "filename": filenames[i],
             "sha256": session_sha.get(filenames[i], ""),
             "n_specs": len(chunk),
             **_session_stats(chunk)}
            for i, chunk in enumerate(sessions)
        ],
    }


# ------------------------- plan & CLI -------------------------------------
@dataclass
class GenerationPlan:
    schema_version: Optional[str]
    specs: List[CoverageSpec]
    detection_evidence: List[str]
    sessions: List[List[CoverageSpec]]
    prompts: List[str]
    filenames: List[str]
    source_readiness: str
    expected_totals: Dict[str, int]
    distribution_quality: Dict[str, Dict[str, Any]]
    provenance_index: Dict[str, List[str]]


def plan_generation(
    input_path: Path, session_size: int, variants: int, seed: int,
    source_readiness: str,
    source_map_path: Optional[Path],
    source_material_path: Optional[Path],
    source_attestation_path: Optional[Path],
    balancing_iterations: int = DEFAULT_BALANCING_ITERATIONS,
) -> GenerationPlan:
    if session_size <= 0:
        raise ConfigurationError("session_size must be positive.")
    if variants <= 0:
        raise ConfigurationError("variants must be positive.")
    if source_readiness not in VALID_SOURCE_READINESS:
        raise ConfigurationError("source_readiness invalid.")
    if balancing_iterations < 0:
        raise ConfigurationError("balancing_iterations must be >= 0.")

    source_map, _ = load_source_map(source_map_path)
    source_material, _ = load_source_material(source_material_path)
    source_attestation, _ = load_source_attestation(source_attestation_path)
    root, specs = load_coverage_matrix(
        input_path, source_map, source_material, source_attestation)
    schema_version = root.get("schema_version")

    detection_evidence: List[str] = []
    tiny_score = 0
    for s in specs[:3]:
        if s.id.startswith("TP-CM-"):
            tiny_score += 2; detection_evidence.append(f"id prefix TP-CM- ({s.id})")
        if s.skill.startswith("TP-"):
            tiny_score += 2; detection_evidence.append(f"skill prefix TP- ({s.skill})")
        if s.raw.get("skill_category") in TINY_POPPY_SKILL_CATEGORIES:
            tiny_score += 2; detection_evidence.append("skill_category Tiny Poppy")
        if s.raw.get("primary_source") == TINY_POPPY_PRIMARY_SOURCE:
            tiny_score += 3; detection_evidence.append("primary_source=Autobiography of a Yogi")
    if tiny_score == 0:
        raise ConfigurationError("Input does not appear to be a Tiny Poppy matrix.")
    validate_tiny_poppy_specs(specs, schema_version)

    ordered = balanced_order(specs, session_size, seed, balancing_iterations)
    sessions = split_into_sessions(ordered, session_size)
    filenames = [SESSION_FILENAME_FMT.format(i + 1)
                 for i in range(len(sessions))]
    prompts = [build_prompt(chunk, i + 1, len(sessions), variants,
                            source_readiness)
               for i, chunk in enumerate(sessions)]
    expected = _expected_totals(specs, variants, source_readiness)
    quality = compute_distribution_quality(sessions)
    prov_index: Dict[str, List[str]] = {state: [] for state in ALL_EFFECTIVE}
    for s in specs:
        prov_index[s.effective_status].append(s.id)
    return GenerationPlan(
        schema_version=schema_version, specs=specs,
        detection_evidence=detection_evidence, sessions=sessions,
        prompts=prompts, filenames=filenames,
        source_readiness=source_readiness,
        expected_totals=expected,
        distribution_quality=quality,
        provenance_index=prov_index,
    )


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gen_session.py",
        description=(
            "Generate Tiny Poppy DeepSeek session prompt files. v3.3.2: "
            "strict positive-only attestation; consistent provenance flags; "
            "actual source passages injected into prompts; swap-optimiser "
            "considers absent categories. Enterprise compatibility is not "
            "supported."))
    p.add_argument("--input", type=Path, default=Path("coverage_matrix.yaml"))
    p.add_argument("--output-dir", type=Path, default=Path(DEFAULT_OUTPUT_DIR))
    p.add_argument("--session-size", type=int, default=DEFAULT_SESSION_SIZE)
    p.add_argument("--variants", type=int, default=DEFAULT_VARIANTS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--source-readiness",
                   choices=sorted(VALID_SOURCE_READINESS), default="strict")
    p.add_argument("--source-map", type=Path, default=None,
                   help="Optional {coverage_id: status} or "
                        "{coverage_id: {status, locator?, edition?}}.")
    p.add_argument("--source-material", type=Path, default=None,
                   help="Optional {coverage_id: passage}. Supplies the actual "
                        "passage text, which is injected into the prompt.")
    p.add_argument("--source-attestation", type=Path, default=None,
                   help="Optional positive-only attestation mapping. Entries "
                        "marked unverified are rejected.")
    p.add_argument("--balancing-iterations", type=int,
                   default=DEFAULT_BALANCING_ITERATIONS)
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--verbose", "-v", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stderr)])
    try:
        try:
            plan = plan_generation(
                args.input, args.session_size, args.variants, args.seed,
                args.source_readiness, args.source_map, args.source_material,
                args.source_attestation, args.balancing_iterations)
        except (InputValidationError, ConfigurationError) as exc:
            logger.error("Invalid input or configuration: %s", exc)
            return 2

        expected_ids = {s.id for s in plan.specs}
        try:
            verify_plan(plan.sessions, plan.prompts, len(plan.specs),
                        expected_ids, args.session_size)
        except OutputError as exc:
            logger.error("Plan verification failed: %s", exc)
            return 5
        logger.info("Plan verification passed.")

        c = plan.expected_totals
        logger.info(
            "Plan: mode=%s, sessions=%d, specs=%d, verified=%d, "
            "pending_att=%d, pending_mat=%d, pending_map=%d, na=%d; "
            "material_supplied=%d, authenticity_verified=%d; "
            "real=%d, awaiting=%d, na_sent=%d, total=%d",
            plan.source_readiness, len(plan.sessions), len(plan.specs),
            c["verified_source_rows"], c["pending_source_attestation_rows"],
            c["pending_source_material_rows"],
            c["pending_source_mapping_rows"], c["not_applicable_rows"],
            c["source_material_supplied_rows"],
            c["source_authenticity_verified_rows"],
            c["real_examples"], c["sentinel_awaiting_material"],
            c["sentinel_not_applicable"], c["total_jsonl_lines"])

        if args.validate_only:
            logger.info("--validate-only: no files written.")
            return 0
        if args.dry_run:
            print("=== DRY RUN ===")
            print(f"Mode                    : {plan.source_readiness}")
            print(f"Sessions                : {len(plan.sessions)}")
            for k in ("verified_source_rows", "pending_source_attestation_rows",
                      "pending_source_material_rows",
                      "pending_source_mapping_rows", "not_applicable_rows",
                      "source_material_supplied_rows",
                      "source_authenticity_verified_rows",
                      "real_examples", "sentinel_awaiting_material",
                      "sentinel_not_applicable", "total_jsonl_lines"):
                print(f"  {k:32s}: {c[k]}")
            print("\nDistribution quality — worst per dimension:")
            for d, q in plan.distribution_quality.items():
                print(f"  {d:20s} max_abs_dev={q['max_abs_deviation']:>6} "
                      f"mean_abs_dev={q['mean_abs_deviation']:>6} "
                      f"worst_value={q['worst_value']!r}")
            return 0

        target_files = list(plan.filenames) + [MANIFEST_FILENAME, REPORT_FILENAME]
        existing = [args.output_dir / f for f in target_files
                    if (args.output_dir / f).exists()]
        if existing and not args.force:
            logger.error(
                "Refusing to overwrite %d existing file(s) without --force: %s",
                len(existing), [p.name for p in existing[:5]])
            return 3

        args.output_dir.mkdir(parents=True, exist_ok=True)
        staging = args.output_dir / f".staging_{uuid.uuid4().hex[:8]}"
        staging.mkdir()
        try:
            for fn, prompt in zip(plan.filenames, plan.prompts):
                _write_text(staging / fn, prompt)
            session_sha = verify_written_files(
                staging, plan.sessions, plan.prompts, plan.filenames)
            logger.info("Staging verification passed (%d files).",
                        len(session_sha))

            input_sha = _sha256_file(args.input)
            _, smap_sha = load_source_map(args.source_map)
            _, smat_sha = load_source_material(args.source_material)
            attested, satt_sha = load_source_attestation(args.source_attestation)
            manifest = build_manifest(
                input_path=args.input, input_sha=input_sha,
                schema_version=plan.schema_version,
                detection_evidence=plan.detection_evidence, seed=args.seed,
                session_size=args.session_size, variants=args.variants,
                mode=plan.source_readiness, sessions=plan.sessions,
                filenames=plan.filenames, session_sha=session_sha,
                source_map_path=args.source_map, source_map_sha=smap_sha,
                source_material_path=args.source_material,
                source_material_sha=smat_sha,
                source_attestation_path=args.source_attestation,
                source_attestation_sha=satt_sha,
                attested_count=len(attested),
                attested_ids=sorted(attested),
                expected_totals=plan.expected_totals,
                distribution_quality=plan.distribution_quality,
                provenance_index=plan.provenance_index,
                balancing_iterations=args.balancing_iterations)
            report = {
                "generator_version": GENERATOR_VERSION,
                "source_readiness": plan.source_readiness,
                "expected": plan.expected_totals,
                "provenance_index": {k: len(v) for k, v in
                                     plan.provenance_index.items()},
                "distribution_quality": plan.distribution_quality,
                "checks": {
                    "plan_verification_passed": True,
                    "staging_verification_passed": True,
                    "per_file_sha256_recorded": True,
                },
                "manifest": manifest,
            }
            _write_yaml(staging / MANIFEST_FILENAME, manifest)
            _write_json(staging / REPORT_FILENAME, report)
            staged_commit(args.output_dir, staging, target_files)
            staging.rmdir()
            logger.info(
                "Transactionally committed %d session files + manifest + "
                "report to %s.", len(plan.filenames), args.output_dir)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return 0
    except OSError as exc:
        logger.error("I/O error: %s", exc)
        return 3
    except GenSessionError as exc:
        logger.error("%s", exc)
        return 5


if __name__ == "__main__":
    sys.exit(main())
