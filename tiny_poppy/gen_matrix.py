#!/usr/bin/env python3
"""
gen_matrix.py — Tiny Poppy HSP Phase 3 coverage-matrix generator.

Architecture
------------
Input loading → input validation → profile validation → candidate enumeration
(per goal) → stratified selection (per goal) → round-robin distribution
(across goals) → row construction → semantic validation → output-schema
validation → atomic YAML write.

Key invariants
--------------
* Input/output constraints are defined PER GOAL, not per skill or per category.
  A row that violates its goal's constraint fails semantic validation.
* Selection uses deficit-based greedy ordering within each goal and round-robin
  across goals. Output is fully deterministic (no random selection by default).
* Difficulty ceilings (beginner=2, intermediate=3, advanced=4) are validated
  against every goal at profile-load time. Incompatible goals fail loudly.
* Source governance: autobiography is primary; supporting sources (Gita,
  Upanishads, Kriya tradition) are permitted only for `contextual_reference`
  skills and are enumerated per row. Locators remain `pending_source_mapping`.
* Library functions raise typed exceptions; only `main()` converts to exit codes.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import logging
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import yaml

logger = logging.getLogger("gen_matrix")

# =============================================================================
# Constants
# =============================================================================
SCHEMA_VERSION = "tiny-poppy-cm-v1"
ID_PREFIX = "TP-CM-"
PRIMARY_SOURCE = "Autobiography of a Yogi"
SUPPORTING_SOURCES: Tuple[str, ...] = (
    "Bhagavad Gita",
    "Upanishads",
    "Kriya Yoga tradition",
)

VALID_CATEGORIES = frozenset({
    "narrative", "chronology", "entity_identification", "event_analysis",
    "source_attribution", "spiritual_teachings", "yogic_concepts",
    "philosophy", "contextual_reference", "knowledge_synthesis",
})

DIFFICULTY_CEILING = {"beginner": 2, "intermediate": 3, "advanced": 4}

INPUT_TYPES = frozenset({
    "passage", "excerpt", "narrative_description", "dialogue", "quotation",
    "event_account", "timeline", "individual_description",
    "relationship_context", "teaching_statement", "conceptual_statement",
    "comparative_passages", "claim", "question_with_context",
})

OUTPUT_TYPES = frozenset({
    "concise_source_grounded_answer", "structured_explanation",
    "chronological_sequence", "event_summary", "relationship_mapping",
    "speaker_attribution", "comparison", "evidence_based_interpretation",
    "conceptual_explanation", "source_boundary_assessment", "synthesis",
})

VALID_SCENARIOS = frozenset({
    "normal", "ambiguous", "incomplete_context", "multi_passage",
    "cross_chapter", "conflicting_account", "book_wide", "source_boundary",
})

VALID_SCOPES = frozenset({
    "single_passage", "passage_with_context", "single_episode",
    "multiple_episodes", "chapter_context", "multiple_passages", "book_wide",
})

VALID_SOURCE_POLICIES = frozenset({
    "primary_only", "primary_with_supporting_context",
})

EVIDENCE_GRANULARITY_BY_SCOPE = {
    "single_passage": "passage",
    "passage_with_context": "passage_with_context",
    "single_episode": "episode",
    "multiple_episodes": "multi_episode",
    "chapter_context": "chapter",
    "multiple_passages": "multiple_passages",
    "book_wide": "book",
}

EVIDENCE_FOCUS_BY_CATEGORY = {
    "narrative": "structural",
    "chronology": "temporal",
    "entity_identification": "entity",
    "event_analysis": "event",
    "source_attribution": "attribution",
    "spiritual_teachings": "conceptual",
    "yogic_concepts": "conceptual",
    "philosophy": "philosophical",
    "contextual_reference": "contextual",
    "knowledge_synthesis": "synthesis",
}

QUESTION_FORM_BY_INPUT = {
    "passage": "contextual_question",
    "excerpt": "contextual_question",
    "narrative_description": "narrative_question",
    "timeline": "temporal_question",
    "event_account": "event_question",
    "individual_description": "entity_question",
    "relationship_context": "relational_question",
    "dialogue": "dialogue_question",
    "quotation": "attribution_question",
    "claim": "claim_check_question",
    "teaching_statement": "conceptual_question",
    "conceptual_statement": "conceptual_question",
    "comparative_passages": "comparative_question",
    "question_with_context": "direct_question",
}

ANSWER_FORM_BY_OUTPUT = {
    "concise_source_grounded_answer": "short_answer",
    "structured_explanation": "structured_answer",
    "chronological_sequence": "ordered_list",
    "event_summary": "summary",
    "relationship_mapping": "mapping",
    "speaker_attribution": "attribution",
    "comparison": "comparison",
    "evidence_based_interpretation": "interpretive_answer",
    "conceptual_explanation": "conceptual_answer",
    "source_boundary_assessment": "boundary_assessment",
    "synthesis": "synthesis_answer",
}

# Cognitive operations and verb extraction
KNOWN_OPERATIONS = frozenset({
    "Recognize", "Identify", "Trace", "Explain", "Order", "Sequence",
    "Distinguish", "Map", "Describe", "Analyze", "Compare", "Attribute",
    "Connect", "Relate", "Interpret", "Classify", "Answer", "Synthesize",
    "Evaluate",
})
VERB_ALIASES: Dict[str, str] = {
    "recognize": "Recognize", "recognizes": "Recognize",
    "recognized": "Recognize", "recognizing": "Recognize",
    "identify": "Identify", "identifies": "Identify",
    "identified": "Identify", "identifying": "Identify",
    "trace": "Trace", "traces": "Trace", "traced": "Trace", "tracing": "Trace",
    "explain": "Explain", "explains": "Explain",
    "explained": "Explain", "explaining": "Explain",
    "order": "Order", "orders": "Order", "ordered": "Order", "ordering": "Order",
    "sequence": "Sequence", "sequences": "Sequence",
    "sequenced": "Sequence", "sequencing": "Sequence",
    "distinguish": "Distinguish", "distinguishes": "Distinguish",
    "distinguished": "Distinguish", "distinguishing": "Distinguish",
    "map": "Map", "maps": "Map", "mapped": "Map", "mapping": "Map",
    "describe": "Describe", "describes": "Describe",
    "described": "Describe", "describing": "Describe",
    "analyze": "Analyze", "analyzes": "Analyze",
    "analyzed": "Analyze", "analyzing": "Analyze",
    "analyse": "Analyze", "analyses": "Analyze",
    "analysed": "Analyze", "analysing": "Analyze",
    "compare": "Compare", "compares": "Compare",
    "compared": "Compare", "comparing": "Compare",
    "attribute": "Attribute", "attributes": "Attribute",
    "attributed": "Attribute", "attributing": "Attribute",
    "connect": "Connect", "connects": "Connect",
    "connected": "Connect", "connecting": "Connect",
    "relate": "Relate", "relates": "Relate",
    "related": "Relate", "relating": "Relate",
    "interpret": "Interpret", "interprets": "Interpret",
    "interpreted": "Interpret", "interpreting": "Interpret",
    "classify": "Classify", "classifies": "Classify",
    "classified": "Classify", "classifying": "Classify",
    "answer": "Answer", "answers": "Answer",
    "answered": "Answer", "answering": "Answer",
    "synthesize": "Synthesize", "synthesizes": "Synthesize",
    "synthesized": "Synthesize", "synthesizing": "Synthesize",
    "synthesise": "Synthesize", "synthesises": "Synthesize",
    "synthesised": "Synthesize", "synthesising": "Synthesize",
    "evaluate": "Evaluate", "evaluates": "Evaluate",
    "evaluated": "Evaluate", "evaluating": "Evaluate",
}

# =============================================================================
# Exceptions
# =============================================================================
class GenMatrixError(Exception):
    """Base class for all gen_matrix errors."""


class InputValidationError(GenMatrixError):
    """Input YAML is structurally invalid."""


class ProfileValidationError(GenMatrixError):
    """A coverage profile is invalid or incompatible with the input skills."""


class CapacityError(GenMatrixError):
    """A skill cannot produce the requested number of unique rows."""


class SemanticValidationError(GenMatrixError):
    """A generated row fails semantic validation."""


class OutputValidationError(GenMatrixError):
    """The output schema is invalid."""


# =============================================================================
# Profile definitions — 59 skills × 4 goals, each with goal-level IO
# =============================================================================
def _g(
    name: str,
    scenario: str,
    diffs: Sequence[int],
    scopes: Sequence[str],
    inputs: Sequence[str],
    outputs: Sequence[str],
) -> Dict[str, Any]:
    return {
        "name": name,
        "scenario": scenario,
        "difficulties": tuple(int(x) for x in diffs),
        "scopes": tuple(scopes),
        "inputs": tuple(inputs),
        "outputs": tuple(outputs),
    }


# Per-category input/output pools. Each goal picks from these; the writer
# is responsible for choosing inputs/outputs that are appropriate for the
# goal's actual learning objective.
_P_NARR = ("passage", "excerpt", "narrative_description", "comparative_passages")
_O_NARR = ("structured_explanation", "concise_source_grounded_answer",
           "evidence_based_interpretation")
_P_CHRON = ("passage", "excerpt", "event_account", "timeline")
_O_CHRON = ("chronological_sequence", "structured_explanation",
            "concise_source_grounded_answer")
_P_ENT = ("passage", "excerpt", "individual_description",
          "relationship_context", "dialogue")
_O_ENT = ("concise_source_grounded_answer", "structured_explanation",
          "relationship_mapping")
_P_EVENT = ("passage", "excerpt", "event_account", "narrative_description",
            "dialogue")
_O_EVENT = ("event_summary", "structured_explanation",
            "evidence_based_interpretation")
_P_ATTR = ("passage", "excerpt", "quotation", "dialogue", "claim")
_O_ATTR = ("speaker_attribution", "source_boundary_assessment",
           "structured_explanation")
_P_TEACH = ("passage", "excerpt", "teaching_statement", "dialogue", "quotation")
_O_TEACH = ("conceptual_explanation", "structured_explanation",
            "concise_source_grounded_answer")
_P_YOGA = ("passage", "excerpt", "conceptual_statement",
           "narrative_description", "quotation")
_O_YOGA = ("conceptual_explanation", "structured_explanation",
           "evidence_based_interpretation")
_P_PHIL = ("passage", "excerpt", "conceptual_statement", "quotation",
           "comparative_passages")
_O_PHIL = ("conceptual_explanation", "evidence_based_interpretation",
           "comparison")
_P_CTX = ("passage", "excerpt", "comparative_passages", "quotation",
          "conceptual_statement")
_O_CTX = ("evidence_based_interpretation", "source_boundary_assessment",
          "structured_explanation")
_P_SYN = ("passage", "excerpt", "comparative_passages", "question_with_context",
          "claim", "narrative_description")
_O_SYN = ("synthesis", "structured_explanation",
          "evidence_based_interpretation", "concise_source_grounded_answer")


SKILL_PROFILES: Dict[str, List[Dict[str, Any]]] = {
    # ---------------------------------------------------------------- TP-01
    "TP-01-001": [
        _g("recognize_narrative_arc", "normal", [1, 2],
           ["chapter_context", "book_wide"],
           ["passage", "excerpt", "narrative_description"],
           ["structured_explanation", "concise_source_grounded_answer"]),
        _g("recognize_major_sections", "normal", [1, 2],
           ["chapter_context", "book_wide"],
           ["passage", "excerpt", "narrative_description"],
           ["structured_explanation", "concise_source_grounded_answer"]),
        _g("recognize_organizing_principle", "ambiguous", [2],
           ["chapter_context", "book_wide"],
           ["passage", "narrative_description", "comparative_passages"],
           ["evidence_based_interpretation", "structured_explanation"]),
        _g("recognize_structural_coherence", "multi_passage", [2],
           ["book_wide", "multiple_episodes"],
           ["narrative_description", "comparative_passages", "excerpt"],
           ["evidence_based_interpretation", "structured_explanation"]),
    ],
    "TP-01-002": [
        _g("identify_chapter_divisions", "normal", [1, 2],
           ["chapter_context", "single_passage"],
           ["passage", "excerpt", "narrative_description"],
           ["structured_explanation", "concise_source_grounded_answer"]),
        _g("identify_narrative_units", "normal", [1, 2],
           ["chapter_context", "passage_with_context"],
           ["passage", "excerpt", "narrative_description"],
           ["structured_explanation", "concise_source_grounded_answer"]),
        _g("identify_section_boundaries", "normal", [2],
           ["chapter_context", "passage_with_context"],
           ["excerpt", "narrative_description", "comparative_passages"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("identify_chapter_groupings", "multi_passage", [2],
           ["book_wide", "multiple_episodes"],
           ["excerpt", "comparative_passages", "narrative_description"],
           ["structured_explanation", "evidence_based_interpretation"]),
    ],
    "TP-01-003": [
        _g("identify_recurring_theme", "normal", [2, 3],
           ["single_passage", "passage_with_context"],
           ["passage", "excerpt", "narrative_description"],
           ["structured_explanation", "concise_source_grounded_answer"]),
        _g("identify_thematic_repetition", "multi_passage", [2, 3],
           ["multiple_passages", "multiple_episodes"],
           ["excerpt", "comparative_passages", "narrative_description"],
           ["evidence_based_interpretation", "structured_explanation"]),
        _g("identify_thematic_contrast", "ambiguous", [2, 3],
           ["multiple_passages", "chapter_context"],
           ["comparative_passages", "excerpt", "narrative_description"],
           ["evidence_based_interpretation", "structured_explanation"]),
        _g("identify_cross_chapter_theme", "cross_chapter", [2, 3],
           ["chapter_context", "book_wide"],
           ["excerpt", "comparative_passages"],
           ["evidence_based_interpretation", "structured_explanation"]),
    ],
    "TP-01-004": [
        _g("trace_episode_sequence", "normal", [2, 3],
           ["single_episode", "multiple_episodes"],
           ["passage", "event_account", "narrative_description"],
           ["structured_explanation", "chronological_sequence"]),
        _g("trace_narrative_development", "multi_passage", [2, 3],
           ["multiple_episodes", "chapter_context"],
           ["excerpt", "narrative_description", "comparative_passages"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("trace_biographical_arc", "book_wide", [2, 3],
           ["book_wide", "multiple_episodes"],
           ["narrative_description", "comparative_passages"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("trace_thematic_progression", "multi_passage", [2, 3],
           ["multiple_passages", "chapter_context"],
           ["comparative_passages", "excerpt", "narrative_description"],
           ["structured_explanation", "evidence_based_interpretation"]),
    ],
    "TP-01-005": [
        _g("explain_chapter_theme_link", "normal", [3, 4],
           ["chapter_context", "passage_with_context"],
           ["passage", "narrative_description", "excerpt"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("explain_ordering_effect", "multi_passage", [3, 4],
           ["multiple_episodes", "chapter_context"],
           ["comparative_passages", "narrative_description"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("explain_structural_emphasis", "ambiguous", [3, 4],
           ["chapter_context", "multiple_passages"],
           ["comparative_passages", "narrative_description"],
           ["evidence_based_interpretation", "structured_explanation"]),
        _g("explain_architecture_theme_relation", "book_wide", [3, 4],
           ["book_wide", "multiple_episodes"],
           ["comparative_passages", "narrative_description"],
           ["evidence_based_interpretation", "structured_explanation"]),
    ],
    # ---------------------------------------------------------------- TP-02
    "TP-02-001": [
        _g("identify_explicit_date_marker", "normal", [1, 2],
           ["single_passage", "passage_with_context"],
           ["passage", "excerpt", "timeline"],
           ["concise_source_grounded_answer", "structured_explanation"]),
        _g("identify_life_stage_reference", "normal", [1, 2],
           ["single_passage", "passage_with_context"],
           ["passage", "excerpt", "narrative_description"],
           ["concise_source_grounded_answer", "structured_explanation"]),
        _g("identify_relative_time_marker", "ambiguous", [2],
           ["single_passage", "passage_with_context"],
           ["passage", "excerpt", "timeline"],
           ["structured_explanation", "concise_source_grounded_answer"]),
        _g("identify_time_sequence_signal", "normal", [2],
           ["passage_with_context", "single_episode"],
           ["passage", "event_account", "timeline"],
           ["structured_explanation", "chronological_sequence"]),
    ],
    "TP-02-002": [
        _g("identify_single_milestone", "normal", [1, 2],
           ["single_passage", "passage_with_context"],
           ["passage", "excerpt", "event_account"],
           ["concise_source_grounded_answer", "structured_explanation"]),
        _g("identify_multiple_milestones", "multi_passage", [2],
           ["multiple_episodes", "chapter_context"],
           ["event_account", "timeline", "comparative_passages"],
           ["structured_explanation", "chronological_sequence"]),
        _g("identify_milestone_context", "normal", [2],
           ["passage_with_context", "single_episode"],
           ["passage", "event_account", "narrative_description"],
           ["structured_explanation", "concise_source_grounded_answer"]),
        _g("identify_milestone_significance", "ambiguous", [2],
           ["passage_with_context", "chapter_context"],
           ["event_account", "narrative_description"],
           ["structured_explanation", "evidence_based_interpretation"]),
    ],
    "TP-02-003": [
        _g("order_adjacent_periods", "normal", [2, 3],
           ["multiple_episodes"],
           ["timeline", "event_account", "excerpt"],
           ["chronological_sequence", "structured_explanation"]),
        _g("order_multiple_periods", "multi_passage", [2, 3],
           ["multiple_episodes", "chapter_context"],
           ["timeline", "comparative_passages", "event_account"],
           ["chronological_sequence", "structured_explanation"]),
        _g("order_periods_with_gaps", "incomplete_context", [2, 3],
           ["multiple_episodes", "book_wide"],
           ["timeline", "event_account"],
           ["chronological_sequence", "structured_explanation"]),
        _g("order_full_life_sequence", "book_wide", [2, 3],
           ["book_wide", "multiple_episodes"],
           ["timeline", "comparative_passages"],
           ["chronological_sequence", "structured_explanation"]),
    ],
    "TP-02-004": [
        _g("sequence_short_episode", "normal", [2, 3],
           ["single_episode", "passage_with_context"],
           ["passage", "event_account", "narrative_description"],
           ["chronological_sequence", "structured_explanation"]),
        _g("sequence_episode_with_dialogue", "normal", [2, 3],
           ["single_episode", "passage_with_context"],
           ["dialogue", "event_account", "excerpt"],
           ["chronological_sequence", "structured_explanation"]),
        _g("sequence_complex_episode", "ambiguous", [2, 3],
           ["single_episode", "multiple_episodes"],
           ["narrative_description", "event_account", "comparative_passages"],
           ["chronological_sequence", "structured_explanation"]),
        _g("sequence_episode_with_flashback", "ambiguous", [2, 3],
           ["single_episode", "chapter_context"],
           ["narrative_description", "excerpt"],
           ["chronological_sequence", "structured_explanation"]),
    ],
    "TP-02-005": [
        _g("explain_before_after", "normal", [2, 3],
           ["single_passage", "passage_with_context"],
           ["passage", "event_account", "timeline"],
           ["structured_explanation", "chronological_sequence"]),
        _g("explain_simultaneity", "normal", [2, 3],
           ["passage_with_context", "single_episode"],
           ["event_account", "narrative_description", "timeline"],
           ["structured_explanation", "chronological_sequence"]),
        _g("explain_interleaving", "multi_passage", [2, 3],
           ["multiple_episodes", "chapter_context"],
           ["event_account", "comparative_passages"],
           ["structured_explanation", "chronological_sequence"]),
        _g("explain_temporal_causation", "multi_passage", [2, 3],
           ["multiple_episodes", "chapter_context"],
           ["event_account", "comparative_passages"],
           ["structured_explanation", "evidence_based_interpretation"]),
    ],
    "TP-02-006": [
        _g("distinguish_simple_flashback", "normal", [3, 4],
           ["single_passage", "passage_with_context"],
           ["passage", "narrative_description", "excerpt"],
           ["structured_explanation", "chronological_sequence"]),
        _g("distinguish_multi_flashback", "multi_passage", [3, 4],
           ["multiple_passages", "chapter_context"],
           ["narrative_description", "comparative_passages"],
           ["structured_explanation", "chronological_sequence"]),
        _g("distinguish_nested_timeline", "ambiguous", [3, 4],
           ["chapter_context", "multiple_episodes"],
           ["narrative_description", "comparative_passages"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("distinguish_full_narrative_chronology", "book_wide", [3, 4],
           ["book_wide", "multiple_episodes"],
           ["comparative_passages", "narrative_description"],
           ["evidence_based_interpretation", "structured_explanation"]),
    ],
    # ---------------------------------------------------------------- TP-03
    "TP-03-001": [
        _g("identify_single_named_individual", "normal", [1, 2],
           ["single_passage"],
           ["passage", "excerpt", "individual_description"],
           ["concise_source_grounded_answer", "structured_explanation"]),
        _g("identify_multiple_named_individuals", "normal", [1, 2],
           ["single_passage", "passage_with_context"],
           ["passage", "excerpt", "individual_description"],
           ["concise_source_grounded_answer", "structured_explanation"]),
        _g("identify_individual_from_context", "ambiguous", [2],
           ["passage_with_context", "single_episode"],
           ["passage", "individual_description", "dialogue"],
           ["concise_source_grounded_answer", "structured_explanation"]),
        _g("identify_individual_across_episodes", "multi_passage", [2],
           ["multiple_episodes", "chapter_context"],
           ["individual_description", "dialogue"],
           ["concise_source_grounded_answer", "structured_explanation"]),
    ],
    "TP-03-002": [
        _g("identify_stated_role", "normal", [1, 2],
           ["single_passage"],
           ["passage", "excerpt", "individual_description"],
           ["concise_source_grounded_answer", "structured_explanation"]),
        _g("identify_role_from_interaction", "normal", [1, 2],
           ["passage_with_context", "single_episode"],
           ["passage", "dialogue", "individual_description"],
           ["concise_source_grounded_answer", "structured_explanation"]),
        _g("identify_implicit_role", "ambiguous", [2],
           ["passage_with_context", "chapter_context"],
           ["passage", "dialogue", "individual_description"],
           ["structured_explanation", "concise_source_grounded_answer"]),
        _g("identify_role_across_episodes", "multi_passage", [2],
           ["multiple_episodes", "chapter_context"],
           ["individual_description", "dialogue"],
           ["structured_explanation", "concise_source_grounded_answer"]),
    ],
    "TP-03-003": [
        _g("map_teacher_student_relation", "normal", [2, 3],
           ["single_episode", "passage_with_context"],
           ["passage", "dialogue", "relationship_context"],
           ["relationship_mapping", "structured_explanation"]),
        _g("map_family_relation", "normal", [2, 3],
           ["single_episode", "passage_with_context"],
           ["passage", "dialogue", "individual_description"],
           ["relationship_mapping", "structured_explanation"]),
        _g("map_multi_person_network", "multi_passage", [2, 3],
           ["multiple_episodes", "chapter_context"],
           ["relationship_context", "dialogue"],
           ["relationship_mapping", "structured_explanation"]),
        _g("map_relation_change_over_time", "multi_passage", [2, 3],
           ["multiple_episodes", "chapter_context"],
           ["relationship_context", "comparative_passages"],
           ["relationship_mapping", "evidence_based_interpretation"]),
    ],
    "TP-03-004": [
        _g("describe_single_interaction", "normal", [2, 3],
           ["single_passage", "single_episode"],
           ["passage", "dialogue", "individual_description"],
           ["structured_explanation", "concise_source_grounded_answer"]),
        _g("describe_dialogue_exchange", "normal", [2, 3],
           ["single_episode", "passage_with_context"],
           ["dialogue", "excerpt"],
           ["structured_explanation", "concise_source_grounded_answer"]),
        _g("describe_extended_interaction", "multi_passage", [2, 3],
           ["single_episode", "passage_with_context"],
           ["dialogue", "narrative_description", "excerpt"],
           ["structured_explanation", "concise_source_grounded_answer"]),
        _g("describe_cross_episode_interaction", "multi_passage", [2, 3],
           ["multiple_episodes", "chapter_context"],
           ["dialogue", "comparative_passages"],
           ["structured_explanation", "evidence_based_interpretation"]),
    ],
    "TP-03-005": [
        _g("explain_narrative_role", "normal", [3, 4],
           ["passage_with_context", "single_episode"],
           ["passage", "individual_description", "relationship_context"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("explain_teaching_significance", "normal", [3, 4],
           ["passage_with_context", "chapter_context"],
           ["passage", "dialogue"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("explain_symbolic_significance", "ambiguous", [3, 4],
           ["passage_with_context", "multiple_passages"],
           ["individual_description", "comparative_passages"],
           ["evidence_based_interpretation", "structured_explanation"]),
        _g("explain_multi_episode_significance", "multi_passage", [3, 4],
           ["multiple_episodes", "chapter_context"],
           ["comparative_passages", "dialogue"],
           ["evidence_based_interpretation", "structured_explanation"]),
    ],
    "TP-03-006": [
        _g("distinguish_direct_description", "normal", [3, 4],
           ["single_passage"],
           ["passage", "excerpt", "individual_description"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("distinguish_characterization_via_action", "normal", [3, 4],
           ["single_passage", "passage_with_context"],
           ["passage", "dialogue", "individual_description"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("distinguish_characterization_via_speech", "normal", [3, 4],
           ["single_passage", "passage_with_context"],
           ["dialogue", "quotation", "individual_description"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("distinguish_mixed_characterization", "ambiguous", [3, 4],
           ["passage_with_context", "multiple_passages"],
           ["comparative_passages", "dialogue"],
           ["evidence_based_interpretation", "structured_explanation"]),
    ],
    # ---------------------------------------------------------------- TP-04
    "TP-04-001": [
        _g("identify_single_event", "normal", [1, 2],
           ["single_passage"],
           ["passage", "excerpt", "event_account"],
           ["concise_source_grounded_answer", "event_summary"]),
        _g("identify_multiple_events", "normal", [1, 2],
           ["single_passage", "passage_with_context"],
           ["passage", "excerpt", "event_account"],
           ["concise_source_grounded_answer", "event_summary"]),
        _g("identify_major_vs_minor_event", "ambiguous", [2],
           ["passage_with_context", "single_episode"],
           ["passage", "event_account", "narrative_description"],
           ["structured_explanation", "event_summary"]),
        _g("identify_events_across_episodes", "multi_passage", [2],
           ["multiple_episodes", "chapter_context"],
           ["event_account", "comparative_passages"],
           ["structured_explanation", "event_summary"]),
    ],
    "TP-04-002": [
        _g("describe_local_context", "normal", [1, 2],
           ["single_passage", "passage_with_context"],
           ["passage", "excerpt", "event_account"],
           ["structured_explanation", "concise_source_grounded_answer"]),
        _g("describe_episode_context", "normal", [2],
           ["single_episode", "passage_with_context"],
           ["passage", "event_account", "narrative_description"],
           ["structured_explanation", "event_summary"]),
        _g("describe_narrative_context", "multi_passage", [2],
           ["chapter_context", "multiple_episodes"],
           ["event_account", "comparative_passages"],
           ["structured_explanation", "event_summary"]),
        _g("describe_historical_context_in_text", "ambiguous", [2],
           ["passage_with_context", "chapter_context"],
           ["passage", "narrative_description", "comparative_passages"],
           ["structured_explanation", "evidence_based_interpretation"]),
    ],
    "TP-04-003": [
        _g("explain_immediate_significance", "normal", [2, 3],
           ["single_passage", "passage_with_context"],
           ["passage", "event_account", "excerpt"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("explain_narrative_significance", "normal", [2, 3],
           ["single_episode", "passage_with_context"],
           ["passage", "event_account", "narrative_description"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("explain_teaching_significance", "normal", [2, 3],
           ["passage_with_context", "chapter_context"],
           ["event_account", "comparative_passages"],
           ["evidence_based_interpretation", "structured_explanation"]),
        _g("explain_cross_episode_significance", "multi_passage", [2, 3],
           ["multiple_episodes", "chapter_context"],
           ["comparative_passages", "event_account"],
           ["evidence_based_interpretation", "structured_explanation"]),
    ],
    "TP-04-004": [
        _g("analyze_immediate_cause", "normal", [2, 3],
           ["single_episode", "passage_with_context"],
           ["passage", "event_account", "narrative_description"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("analyze_immediate_consequence", "normal", [2, 3],
           ["single_episode", "passage_with_context"],
           ["passage", "event_account", "narrative_description"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("analyze_causal_chain", "multi_passage", [2, 3],
           ["multiple_episodes", "chapter_context"],
           ["event_account", "comparative_passages"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("analyze_long_term_effect", "ambiguous", [2, 3],
           ["multiple_episodes", "chapter_context"],
           ["comparative_passages", "narrative_description"],
           ["evidence_based_interpretation", "structured_explanation"]),
    ],
    "TP-04-005": [
        _g("compare_similar_episodes", "multi_passage", [3, 4],
           ["multiple_episodes"],
           ["event_account", "comparative_passages", "narrative_description"],
           ["comparison", "structured_explanation"]),
        _g("compare_contrasting_episodes", "multi_passage", [3, 4],
           ["multiple_episodes", "chapter_context"],
           ["event_account", "comparative_passages"],
           ["comparison", "structured_explanation"]),
        _g("compare_thematic_parallel", "ambiguous", [3, 4],
           ["multiple_passages", "chapter_context"],
           ["comparative_passages", "narrative_description"],
           ["comparison", "evidence_based_interpretation"]),
        _g("compare_cross_chapter_episodes", "cross_chapter", [3, 4],
           ["chapter_context", "book_wide"],
           ["comparative_passages", "event_account"],
           ["comparison", "evidence_based_interpretation"]),
    ],
    "TP-04-006": [
        _g("distinguish_stated_event", "normal", [3, 4],
           ["single_passage"],
           ["passage", "excerpt", "event_account"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("distinguish_event_with_commentary", "normal", [3, 4],
           ["single_passage", "passage_with_context"],
           ["passage", "event_account", "narrative_description"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("distinguish_event_with_reflection", "ambiguous", [3, 4],
           ["passage_with_context", "single_episode"],
           ["narrative_description", "event_account"],
           ["evidence_based_interpretation", "structured_explanation"]),
        _g("distinguish_event_with_doctrine", "ambiguous", [3, 4],
           ["passage_with_context", "multiple_passages"],
           ["comparative_passages", "narrative_description"],
           ["evidence_based_interpretation", "structured_explanation"]),
    ],
    # ---------------------------------------------------------------- TP-05
    "TP-05-001": [
        _g("distinguish_simple_quotation", "normal", [1, 2],
           ["single_passage"],
           ["passage", "quotation", "excerpt"],
           ["speaker_attribution", "structured_explanation"]),
        _g("distinguish_indirect_speech", "normal", [1, 2],
           ["single_passage", "passage_with_context"],
           ["passage", "quotation", "excerpt"],
           ["speaker_attribution", "structured_explanation"]),
        _g("distinguish_mixed_voice", "ambiguous", [2],
           ["passage_with_context", "single_episode"],
           ["passage", "dialogue", "narrative_description"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("distinguish_complex_attribution", "ambiguous", [2],
           ["passage_with_context", "multiple_passages"],
           ["dialogue", "comparative_passages"],
           ["structured_explanation", "evidence_based_interpretation"]),
    ],
    "TP-05-002": [
        _g("attribute_single_statement", "normal", [1, 2],
           ["single_passage"],
           ["passage", "quotation", "excerpt"],
           ["speaker_attribution", "structured_explanation"]),
        _g("attribute_multiple_statements", "normal", [2],
           ["passage_with_context", "single_episode"],
           ["dialogue", "quotation", "excerpt"],
           ["speaker_attribution", "structured_explanation"]),
        _g("attribute_implicit_speaker", "ambiguous", [2],
           ["passage_with_context", "single_episode"],
           ["passage", "dialogue", "narrative_description"],
           ["speaker_attribution", "evidence_based_interpretation"]),
        _g("attribute_statements_across_episode", "multi_passage", [2],
           ["multiple_episodes", "chapter_context"],
           ["dialogue", "comparative_passages"],
           ["speaker_attribution", "structured_explanation"]),
    ],
    "TP-05-003": [
        _g("identify_first_person_account", "normal", [2, 3],
           ["single_passage"],
           ["passage", "excerpt", "quotation"],
           ["concise_source_grounded_answer", "structured_explanation"]),
        _g("identify_testimony_passage", "normal", [2, 3],
           ["passage_with_context", "single_episode"],
           ["passage", "narrative_description", "quotation"],
           ["concise_source_grounded_answer", "structured_explanation"]),
        _g("identify_testimony_boundary", "ambiguous", [2, 3],
           ["passage_with_context", "multiple_passages"],
           ["narrative_description", "comparative_passages"],
           ["structured_explanation", "source_boundary_assessment"]),
        _g("identify_testimony_across_episodes", "multi_passage", [2, 3],
           ["multiple_episodes", "chapter_context"],
           ["narrative_description", "comparative_passages"],
           ["structured_explanation", "source_boundary_assessment"]),
    ],
    "TP-05-004": [
        _g("distinguish_personal_account", "normal", [3, 4],
           ["single_passage"],
           ["passage", "excerpt", "claim"],
           ["source_boundary_assessment", "structured_explanation"]),
        _g("distinguish_account_with_verification", "source_boundary", [3, 4],
           ["passage_with_context", "single_episode"],
           ["passage", "claim", "narrative_description"],
           ["source_boundary_assessment", "evidence_based_interpretation"]),
        _g("distinguish_claim_scope", "source_boundary", [3, 4],
           ["passage_with_context", "multiple_passages"],
           ["claim", "comparative_passages"],
           ["source_boundary_assessment", "structured_explanation"]),
        _g("distinguish_full_source_boundary", "source_boundary", [3, 4],
           ["multiple_passages", "chapter_context"],
           ["claim", "comparative_passages", "narrative_description"],
           ["source_boundary_assessment", "evidence_based_interpretation"]),
    ],
    "TP-05-005": [
        _g("explain_claim_scope", "normal", [3, 4],
           ["single_passage", "passage_with_context"],
           ["passage", "claim", "quotation"],
           ["structured_explanation", "source_boundary_assessment"]),
        _g("explain_verification_limits", "ambiguous", [3, 4],
           ["passage_with_context", "single_episode"],
           ["claim", "narrative_description", "comparative_passages"],
           ["source_boundary_assessment", "evidence_based_interpretation"]),
        _g("explain_testimony_limits", "source_boundary", [3, 4],
           ["passage_with_context", "multiple_passages"],
           ["claim", "comparative_passages"],
           ["source_boundary_assessment", "evidence_based_interpretation"]),
        _g("explain_full_source_limits", "source_boundary", [3, 4],
           ["multiple_passages", "chapter_context"],
           ["claim", "comparative_passages"],
           ["source_boundary_assessment", "evidence_based_interpretation"]),
    ],
    "TP-05-006": [
        _g("recognize_framing_language", "normal", [2, 3],
           ["single_passage"],
           ["passage", "excerpt", "narrative_description"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("recognize_evaluative_comment", "normal", [2, 3],
           ["single_passage", "passage_with_context"],
           ["passage", "narrative_description", "quotation"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("recognize_perspective_bias", "ambiguous", [2, 3],
           ["passage_with_context", "single_episode"],
           ["passage", "narrative_description", "comparative_passages"],
           ["evidence_based_interpretation", "structured_explanation"]),
        _g("recognize_perspective_across_episodes", "multi_passage", [2, 3],
           ["multiple_episodes", "chapter_context"],
           ["comparative_passages", "narrative_description"],
           ["evidence_based_interpretation", "structured_explanation"]),
    ],
    # ---------------------------------------------------------------- TP-06
    "TP-06-001": [
        _g("identify_single_teaching", "normal", [1, 2],
           ["single_passage"],
           ["passage", "teaching_statement", "excerpt"],
           ["concise_source_grounded_answer", "structured_explanation"]),
        _g("identify_multiple_teachings", "normal", [1, 2],
           ["single_passage", "passage_with_context"],
           ["passage", "teaching_statement", "excerpt"],
           ["concise_source_grounded_answer", "structured_explanation"]),
        _g("identify_teaching_in_dialogue", "normal", [2],
           ["single_episode", "passage_with_context"],
           ["dialogue", "teaching_statement", "quotation"],
           ["conceptual_explanation", "structured_explanation"]),
        _g("identify_teaching_across_contexts", "multi_passage", [2],
           ["multiple_passages", "chapter_context"],
           ["teaching_statement", "comparative_passages"],
           ["conceptual_explanation", "structured_explanation"]),
    ],
    "TP-06-002": [
        _g("explain_simple_teaching", "normal", [2, 3],
           ["single_passage"],
           ["passage", "teaching_statement", "excerpt"],
           ["conceptual_explanation", "structured_explanation"]),
        _g("explain_teaching_with_context", "normal", [2, 3],
           ["passage_with_context", "single_episode"],
           ["passage", "teaching_statement", "dialogue"],
           ["conceptual_explanation", "structured_explanation"]),
        _g("explain_teaching_doctrine", "ambiguous", [2, 3],
           ["passage_with_context", "multiple_passages"],
           ["teaching_statement", "comparative_passages"],
           ["conceptual_explanation", "evidence_based_interpretation"]),
        _g("explain_teaching_components", "multi_passage", [2, 3],
           ["multiple_passages", "chapter_context"],
           ["teaching_statement", "comparative_passages"],
           ["conceptual_explanation", "structured_explanation"]),
    ],
    "TP-06-003": [
        _g("connect_teaching_to_episode", "normal", [2, 3],
           ["single_episode", "passage_with_context"],
           ["passage", "teaching_statement", "narrative_description"],
           ["structured_explanation", "conceptual_explanation"]),
        _g("connect_teaching_to_teacher", "normal", [2, 3],
           ["single_episode", "passage_with_context"],
           ["dialogue", "teaching_statement", "quotation"],
           ["structured_explanation", "conceptual_explanation"]),
        _g("connect_teaching_to_lesson", "normal", [2, 3],
           ["passage_with_context", "chapter_context"],
           ["teaching_statement", "narrative_description"],
           ["structured_explanation", "conceptual_explanation"]),
        _g("connect_teaching_across_episodes", "multi_passage", [2, 3],
           ["multiple_episodes", "chapter_context"],
           ["teaching_statement", "comparative_passages"],
           ["structured_explanation", "conceptual_explanation"]),
    ],
    "TP-06-004": [
        _g("distinguish_attributed_teaching", "normal", [3, 4],
           ["single_passage"],
           ["passage", "teaching_statement", "quotation"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("distinguish_teaching_vs_editorial", "normal", [3, 4],
           ["passage_with_context", "single_episode"],
           ["passage", "teaching_statement", "dialogue"],
           ["structured_explanation", "source_boundary_assessment"]),
        _g("distinguish_teaching_vs_reflection", "ambiguous", [3, 4],
           ["passage_with_context", "multiple_passages"],
           ["teaching_statement", "comparative_passages"],
           ["structured_explanation", "source_boundary_assessment"]),
        _g("distinguish_teaching_vs_doctrine", "ambiguous", [3, 4],
           ["multiple_passages", "chapter_context"],
           ["teaching_statement", "comparative_passages"],
           ["source_boundary_assessment", "evidence_based_interpretation"]),
    ],
    "TP-06-005": [
        _g("compare_similar_teachings", "multi_passage", [3, 4],
           ["multiple_passages"],
           ["teaching_statement", "comparative_passages", "quotation"],
           ["comparison", "conceptual_explanation"]),
        _g("compare_contrasting_teachings", "multi_passage", [3, 4],
           ["multiple_passages", "chapter_context"],
           ["teaching_statement", "comparative_passages"],
           ["comparison", "conceptual_explanation"]),
        _g("compare_teaching_emphasis", "ambiguous", [3, 4],
           ["multiple_passages", "chapter_context"],
           ["teaching_statement", "comparative_passages"],
           ["comparison", "evidence_based_interpretation"]),
        _g("compare_cross_chapter_teachings", "cross_chapter", [3, 4],
           ["chapter_context", "book_wide"],
           ["teaching_statement", "comparative_passages"],
           ["comparison", "evidence_based_interpretation"]),
    ],
    "TP-06-006": [
        _g("explain_stated_lesson", "normal", [2, 3],
           ["single_passage"],
           ["passage", "teaching_statement", "excerpt"],
           ["conceptual_explanation", "structured_explanation"]),
        _g("explain_implied_lesson", "normal", [2, 3],
           ["passage_with_context", "single_episode"],
           ["passage", "teaching_statement", "narrative_description"],
           ["conceptual_explanation", "structured_explanation"]),
        _g("explain_lesson_application", "ambiguous", [2, 3],
           ["passage_with_context", "single_episode"],
           ["teaching_statement", "narrative_description"],
           ["conceptual_explanation", "evidence_based_interpretation"]),
        _g("explain_lesson_across_episodes", "multi_passage", [2, 3],
           ["multiple_episodes", "chapter_context"],
           ["teaching_statement", "comparative_passages"],
           ["conceptual_explanation", "structured_explanation"]),
    ],
    # ---------------------------------------------------------------- TP-07
    "TP-07-001": [
        _g("identify_single_concept", "normal", [1, 2],
           ["single_passage"],
           ["passage", "conceptual_statement", "excerpt"],
           ["conceptual_explanation", "structured_explanation"]),
        _g("identify_multiple_concepts", "normal", [1, 2],
           ["single_passage", "passage_with_context"],
           ["passage", "conceptual_statement", "excerpt"],
           ["conceptual_explanation", "structured_explanation"]),
        _g("identify_concept_in_dialogue", "normal", [2],
           ["single_episode", "passage_with_context"],
           ["dialogue", "conceptual_statement", "quotation"],
           ["conceptual_explanation", "structured_explanation"]),
        _g("identify_concept_across_contexts", "multi_passage", [2],
           ["multiple_passages", "chapter_context"],
           ["conceptual_statement", "comparative_passages"],
           ["conceptual_explanation", "structured_explanation"]),
    ],
    "TP-07-002": [
        _g("explain_single_practice", "normal", [2, 3],
           ["single_passage"],
           ["passage", "conceptual_statement", "excerpt"],
           ["conceptual_explanation", "structured_explanation"]),
        _g("explain_practice_steps", "normal", [2, 3],
           ["passage_with_context", "single_episode"],
           ["passage", "narrative_description", "conceptual_statement"],
           ["conceptual_explanation", "structured_explanation"]),
        _g("explain_practice_context", "normal", [2, 3],
           ["passage_with_context", "single_episode"],
           ["narrative_description", "conceptual_statement"],
           ["conceptual_explanation", "structured_explanation"]),
        _g("explain_practice_variations", "multi_passage", [2, 3],
           ["multiple_passages", "chapter_context"],
           ["conceptual_statement", "comparative_passages"],
           ["conceptual_explanation", "evidence_based_interpretation"]),
    ],
    "TP-07-003": [
        _g("describe_single_experience", "normal", [2, 3],
           ["single_passage"],
           ["passage", "narrative_description", "excerpt"],
           ["structured_explanation", "conceptual_explanation"]),
        _g("describe_experience_context", "normal", [2, 3],
           ["passage_with_context", "single_episode"],
           ["passage", "narrative_description"],
           ["structured_explanation", "conceptual_explanation"]),
        _g("describe_experience_quality", "ambiguous", [2, 3],
           ["passage_with_context", "single_episode"],
           ["narrative_description", "conceptual_statement"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("describe_experience_series", "multi_passage", [2, 3],
           ["multiple_episodes", "chapter_context"],
           ["narrative_description", "comparative_passages"],
           ["structured_explanation", "evidence_based_interpretation"]),
    ],
    "TP-07-004": [
        _g("relate_concept_to_single_practice", "normal", [2, 3],
           ["single_passage", "passage_with_context"],
           ["passage", "conceptual_statement", "excerpt"],
           ["conceptual_explanation", "structured_explanation"]),
        _g("relate_concept_to_practice_context", "normal", [2, 3],
           ["passage_with_context", "single_episode"],
           ["passage", "narrative_description", "conceptual_statement"],
           ["conceptual_explanation", "structured_explanation"]),
        _g("relate_multiple_concepts_to_practice", "multi_passage", [2, 3],
           ["multiple_passages", "chapter_context"],
           ["conceptual_statement", "comparative_passages"],
           ["conceptual_explanation", "evidence_based_interpretation"]),
        _g("relate_concept_practice_across_chapters", "cross_chapter", [2, 3],
           ["chapter_context", "book_wide"],
           ["conceptual_statement", "comparative_passages"],
           ["conceptual_explanation", "evidence_based_interpretation"]),
    ],
    "TP-07-005": [
        _g("distinguish_descriptive_passage", "normal", [3, 4],
           ["single_passage"],
           ["passage", "conceptual_statement", "excerpt"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("distinguish_description_vs_doctrine", "ambiguous", [3, 4],
           ["passage_with_context", "single_episode"],
           ["passage", "conceptual_statement", "narrative_description"],
           ["structured_explanation", "source_boundary_assessment"]),
        _g("distinguish_doctrinal_extension", "ambiguous", [3, 4],
           ["passage_with_context", "multiple_passages"],
           ["conceptual_statement", "comparative_passages"],
           ["source_boundary_assessment", "evidence_based_interpretation"]),
        _g("distinguish_full_doctrinal_scope", "source_boundary", [3, 4],
           ["multiple_passages", "chapter_context"],
           ["conceptual_statement", "comparative_passages"],
           ["source_boundary_assessment", "evidence_based_interpretation"]),
    ],
    "TP-07-006": [
        _g("explain_local_context", "normal", [3, 4],
           ["single_passage", "passage_with_context"],
           ["passage", "conceptual_statement", "narrative_description"],
           ["conceptual_explanation", "structured_explanation"]),
        _g("explain_episode_context", "normal", [3, 4],
           ["single_episode", "passage_with_context"],
           ["narrative_description", "conceptual_statement"],
           ["conceptual_explanation", "structured_explanation"]),
        _g("explain_narrative_context", "multi_passage", [3, 4],
           ["multiple_episodes", "chapter_context"],
           ["narrative_description", "comparative_passages"],
           ["conceptual_explanation", "evidence_based_interpretation"]),
        _g("explain_tradition_context", "cross_chapter", [3, 4],
           ["chapter_context", "book_wide"],
           ["comparative_passages", "conceptual_statement"],
           ["conceptual_explanation", "evidence_based_interpretation"]),
    ],
    # ---------------------------------------------------------------- TP-08
    "TP-08-001": [
        _g("identify_single_idea", "normal", [1, 2],
           ["single_passage"],
           ["passage", "conceptual_statement", "excerpt"],
           ["conceptual_explanation", "structured_explanation"]),
        _g("identify_multiple_ideas", "normal", [1, 2],
           ["single_passage", "passage_with_context"],
           ["passage", "conceptual_statement", "excerpt"],
           ["conceptual_explanation", "structured_explanation"]),
        _g("identify_idea_in_dialogue", "normal", [2],
           ["single_episode", "passage_with_context"],
           ["dialogue", "conceptual_statement", "quotation"],
           ["conceptual_explanation", "structured_explanation"]),
        _g("identify_idea_across_contexts", "multi_passage", [2],
           ["multiple_passages", "chapter_context"],
           ["conceptual_statement", "comparative_passages"],
           ["conceptual_explanation", "structured_explanation"]),
    ],
    "TP-08-002": [
        _g("explain_idea_in_passage", "normal", [2, 3],
           ["single_passage", "passage_with_context"],
           ["passage", "conceptual_statement", "excerpt"],
           ["conceptual_explanation", "structured_explanation"]),
        _g("explain_idea_in_episode", "normal", [2, 3],
           ["single_episode", "passage_with_context"],
           ["passage", "conceptual_statement", "narrative_description"],
           ["conceptual_explanation", "structured_explanation"]),
        _g("explain_idea_in_narrative", "multi_passage", [2, 3],
           ["multiple_passages", "chapter_context"],
           ["conceptual_statement", "comparative_passages"],
           ["conceptual_explanation", "evidence_based_interpretation"]),
        _g("explain_idea_across_chapters", "cross_chapter", [2, 3],
           ["chapter_context", "book_wide"],
           ["conceptual_statement", "comparative_passages"],
           ["conceptual_explanation", "evidence_based_interpretation"]),
    ],
    "TP-08-003": [
        _g("relate_single_idea_to_self_realisation", "normal", [2, 3],
           ["single_passage", "passage_with_context"],
           ["passage", "conceptual_statement", "excerpt"],
           ["conceptual_explanation", "structured_explanation"]),
        _g("relate_idea_via_teaching", "normal", [2, 3],
           ["passage_with_context", "single_episode"],
           ["conceptual_statement", "teaching_statement", "quotation"],
           ["conceptual_explanation", "structured_explanation"]),
        _g("relate_idea_via_practice", "normal", [2, 3],
           ["passage_with_context", "single_episode"],
           ["conceptual_statement", "narrative_description"],
           ["conceptual_explanation", "structured_explanation"]),
        _g("relate_idea_via_narrative", "multi_passage", [2, 3],
           ["multiple_passages", "chapter_context"],
           ["conceptual_statement", "comparative_passages"],
           ["conceptual_explanation", "evidence_based_interpretation"]),
    ],
    "TP-08-004": [
        _g("interpret_stated_consciousness_idea", "normal", [3, 4],
           ["single_passage"],
           ["passage", "conceptual_statement", "excerpt"],
           ["conceptual_explanation", "evidence_based_interpretation"]),
        _g("interpret_consciousness_in_context", "normal", [3, 4],
           ["passage_with_context", "single_episode"],
           ["passage", "conceptual_statement", "narrative_description"],
           ["conceptual_explanation", "evidence_based_interpretation"]),
        _g("interpret_consciousness_across_passages", "multi_passage", [3, 4],
           ["multiple_passages", "chapter_context"],
           ["conceptual_statement", "comparative_passages"],
           ["evidence_based_interpretation", "conceptual_explanation"]),
        _g("interpret_consciousness_full_scope", "ambiguous", [3, 4],
           ["multiple_passages", "book_wide"],
           ["conceptual_statement", "comparative_passages"],
           ["evidence_based_interpretation", "conceptual_explanation"]),
    ],
    "TP-08-005": [
        _g("compare_two_ideas", "multi_passage", [3, 4],
           ["multiple_passages"],
           ["conceptual_statement", "comparative_passages"],
           ["comparison", "conceptual_explanation"]),
        _g("compare_ideas_across_episodes", "multi_passage", [3, 4],
           ["multiple_passages", "multiple_episodes"],
           ["conceptual_statement", "comparative_passages"],
           ["comparison", "conceptual_explanation"]),
        _g("compare_ideas_across_chapters", "cross_chapter", [3, 4],
           ["chapter_context", "book_wide"],
           ["conceptual_statement", "comparative_passages"],
           ["comparison", "evidence_based_interpretation"]),
        _g("compare_idea_variations", "ambiguous", [3, 4],
           ["multiple_passages", "chapter_context"],
           ["conceptual_statement", "comparative_passages"],
           ["comparison", "evidence_based_interpretation"]),
    ],
    "TP-08-006": [
        _g("explain_stated_implication", "normal", [3, 4],
           ["single_passage"],
           ["passage", "conceptual_statement", "excerpt"],
           ["conceptual_explanation", "structured_explanation"]),
        _g("explain_implication_in_context", "normal", [3, 4],
           ["passage_with_context", "single_episode"],
           ["passage", "conceptual_statement", "narrative_description"],
           ["conceptual_explanation", "evidence_based_interpretation"]),
        _g("explain_supported_extension", "ambiguous", [3, 4],
           ["passage_with_context", "multiple_passages"],
           ["conceptual_statement", "comparative_passages"],
           ["evidence_based_interpretation", "structured_explanation"]),
        _g("explain_full_implication_scope", "ambiguous", [3, 4],
           ["multiple_passages", "chapter_context"],
           ["conceptual_statement", "comparative_passages"],
           ["evidence_based_interpretation", "structured_explanation"]),
    ],
    # ---------------------------------------------------------------- TP-09
    "TP-09-001": [
        _g("identify_single_reference", "normal", [1, 2],
           ["single_passage"],
           ["passage", "conceptual_statement", "excerpt"],
           ["evidence_based_interpretation", "structured_explanation"]),
        _g("identify_reference_type", "normal", [1, 2],
           ["single_passage", "passage_with_context"],
           ["passage", "conceptual_statement", "quotation"],
           ["evidence_based_interpretation", "structured_explanation"]),
        _g("identify_reference_in_context", "normal", [2],
           ["passage_with_context", "single_episode"],
           ["passage", "conceptual_statement", "narrative_description"],
           ["evidence_based_interpretation", "structured_explanation"]),
        _g("identify_references_across_passages", "multi_passage", [2],
           ["multiple_passages", "chapter_context"],
           ["comparative_passages", "conceptual_statement"],
           ["evidence_based_interpretation", "structured_explanation"]),
    ],
    "TP-09-002": [
        _g("explain_supporting_concept_basic", "normal", [2, 3],
           ["single_passage"],
           ["passage", "conceptual_statement", "excerpt"],
           ["evidence_based_interpretation", "conceptual_explanation"]),
        _g("explain_concept_link", "normal", [2, 3],
           ["passage_with_context", "single_episode"],
           ["passage", "conceptual_statement", "narrative_description"],
           ["evidence_based_interpretation", "conceptual_explanation"]),
        _g("explain_concept_contextualised", "ambiguous", [2, 3],
           ["passage_with_context", "multiple_passages"],
           ["conceptual_statement", "comparative_passages"],
           ["source_boundary_assessment", "evidence_based_interpretation"]),
        _g("explain_concept_full_scope", "ambiguous", [2, 3],
           ["multiple_passages", "chapter_context"],
           ["conceptual_statement", "comparative_passages"],
           ["source_boundary_assessment", "evidence_based_interpretation"]),
    ],
    "TP-09-003": [
        _g("relate_reference_to_passage", "normal", [2, 3],
           ["single_passage"],
           ["passage", "conceptual_statement", "excerpt"],
           ["evidence_based_interpretation", "structured_explanation"]),
        _g("relate_reference_to_teaching", "normal", [2, 3],
           ["passage_with_context", "single_episode"],
           ["passage", "teaching_statement", "quotation"],
           ["evidence_based_interpretation", "conceptual_explanation"]),
        _g("relate_reference_to_experience", "normal", [2, 3],
           ["passage_with_context", "single_episode"],
           ["passage", "narrative_description", "conceptual_statement"],
           ["evidence_based_interpretation", "conceptual_explanation"]),
        _g("relate_reference_across_episodes", "multi_passage", [2, 3],
           ["multiple_passages", "chapter_context"],
           ["comparative_passages", "conceptual_statement"],
           ["evidence_based_interpretation", "conceptual_explanation"]),
    ],
    "TP-09-004": [
        _g("distinguish_primary_source", "normal", [3, 4],
           ["single_passage"],
           ["passage", "conceptual_statement", "quotation"],
           ["source_boundary_assessment", "structured_explanation"]),
        _g("distinguish_supporting_usage", "normal", [3, 4],
           ["passage_with_context", "single_episode"],
           ["passage", "conceptual_statement", "comparative_passages"],
           ["source_boundary_assessment", "evidence_based_interpretation"]),
        _g("distinguish_primary_supporting_mix", "ambiguous", [3, 4],
           ["passage_with_context", "multiple_passages"],
           ["conceptual_statement", "comparative_passages"],
           ["source_boundary_assessment", "evidence_based_interpretation"]),
        _g("distinguish_full_source_hierarchy", "ambiguous", [3, 4],
           ["multiple_passages", "chapter_context"],
           ["comparative_passages", "conceptual_statement"],
           ["source_boundary_assessment", "evidence_based_interpretation"]),
    ],
    "TP-09-005": [
        _g("classify_contextual_reference", "ambiguous", [3, 4],
           ["single_passage"],
           ["passage", "conceptual_statement", "excerpt"],
           ["source_boundary_assessment", "structured_explanation"]),
        _g("classify_reference_scope", "ambiguous", [3, 4],
           ["passage_with_context", "single_episode"],
           ["passage", "conceptual_statement", "comparative_passages"],
           ["source_boundary_assessment", "evidence_based_interpretation"]),
        _g("classify_scope_boundary", "ambiguous", [3, 4],
           ["passage_with_context", "multiple_passages"],
           ["conceptual_statement", "comparative_passages"],
           ["source_boundary_assessment", "evidence_based_interpretation"]),
        _g("classify_full_scope", "ambiguous", [3, 4],
           ["multiple_passages", "chapter_context"],
           ["comparative_passages", "conceptual_statement"],
           ["source_boundary_assessment", "evidence_based_interpretation"]),
    ],
    "TP-09-006": [
        _g("compare_two_contextual_explanations", "multi_passage", [3, 4],
           ["multiple_passages"],
           ["conceptual_statement", "comparative_passages"],
           ["comparison", "evidence_based_interpretation"]),
        _g("compare_explanations_across_episodes", "multi_passage", [3, 4],
           ["multiple_passages", "multiple_episodes"],
           ["conceptual_statement", "comparative_passages"],
           ["comparison", "evidence_based_interpretation"]),
        _g("compare_explanations_by_scope", "ambiguous", [3, 4],
           ["multiple_passages", "chapter_context"],
           ["conceptual_statement", "comparative_passages"],
           ["comparison", "source_boundary_assessment"]),
        _g("compare_explanations_across_chapters", "cross_chapter", [3, 4],
           ["chapter_context", "book_wide"],
           ["comparative_passages", "conceptual_statement"],
           ["comparison", "evidence_based_interpretation"]),
    ],
    # ---------------------------------------------------------------- TP-10
    "TP-10-001": [
        _g("answer_single_fact", "normal", [1, 2],
           ["single_passage"],
           ["passage", "question_with_context", "excerpt"],
           ["concise_source_grounded_answer", "structured_explanation"]),
        _g("answer_multiple_facts", "normal", [1, 2],
           ["passage_with_context", "single_episode"],
           ["passage", "question_with_context", "excerpt"],
           ["concise_source_grounded_answer", "structured_explanation"]),
        _g("answer_cross_episode_fact", "multi_passage", [2],
           ["multiple_episodes", "chapter_context"],
           ["question_with_context", "comparative_passages"],
           ["concise_source_grounded_answer", "structured_explanation"]),
        _g("answer_with_attribution", "normal", [2],
           ["single_passage", "passage_with_context"],
           ["passage", "question_with_context", "claim"],
           ["concise_source_grounded_answer", "structured_explanation"]),
    ],
    "TP-10-002": [
        _g("interpret_short_passage", "normal", [2, 3],
           ["single_passage"],
           ["passage", "excerpt", "narrative_description"],
           ["evidence_based_interpretation", "structured_explanation"]),
        _g("interpret_passage_in_context", "normal", [2, 3],
           ["passage_with_context", "single_episode"],
           ["passage", "narrative_description", "comparative_passages"],
           ["evidence_based_interpretation", "structured_explanation"]),
        _g("interpret_multiple_passages", "multi_passage", [2, 3],
           ["multiple_passages", "chapter_context"],
           ["comparative_passages", "narrative_description"],
           ["evidence_based_interpretation", "structured_explanation"]),
        _g("interpret_ambiguous_passage", "ambiguous", [2, 3],
           ["passage_with_context", "multiple_passages"],
           ["comparative_passages", "narrative_description"],
           ["evidence_based_interpretation", "structured_explanation"]),
    ],
    "TP-10-003": [
        _g("connect_two_elements", "normal", [2, 3],
           ["single_episode", "passage_with_context"],
           ["passage", "narrative_description", "comparative_passages"],
           ["structured_explanation", "synthesis"]),
        _g("connect_three_elements", "normal", [2, 3],
           ["passage_with_context", "single_episode"],
           ["narrative_description", "comparative_passages"],
           ["structured_explanation", "synthesis"]),
        _g("connect_elements_across_episodes", "multi_passage", [2, 3],
           ["multiple_episodes", "chapter_context"],
           ["comparative_passages", "narrative_description"],
           ["structured_explanation", "synthesis"]),
        _g("connect_elements_across_chapters", "cross_chapter", [2, 3],
           ["chapter_context", "multiple_passages"],
           ["comparative_passages", "narrative_description"],
           ["structured_explanation", "synthesis"]),
    ],
    "TP-10-004": [
        _g("synthesize_two_chapters", "cross_chapter", [3, 4],
           ["chapter_context", "multiple_passages"],
           ["comparative_passages", "narrative_description"],
           ["synthesis", "structured_explanation"]),
        _g("synthesize_three_chapters", "cross_chapter", [3, 4],
           ["multiple_passages", "chapter_context"],
           ["comparative_passages", "narrative_description"],
           ["synthesis", "structured_explanation"]),
        _g("synthesize_thematic_across_chapters", "multi_passage", [3, 4],
           ["multiple_passages", "chapter_context"],
           ["comparative_passages", "narrative_description"],
           ["synthesis", "evidence_based_interpretation"]),
        _g("synthesize_book_wide", "book_wide", [3, 4],
           ["book_wide", "multiple_episodes"],
           ["comparative_passages", "narrative_description"],
           ["synthesis", "evidence_based_interpretation"]),
    ],
    "TP-10-005": [
        _g("evaluate_simple_conclusion", "normal", [3, 4],
           ["single_passage", "passage_with_context"],
           ["passage", "claim", "excerpt"],
           ["evidence_based_interpretation", "source_boundary_assessment"]),
        _g("evaluate_conclusion_with_evidence", "normal", [3, 4],
           ["passage_with_context", "single_episode"],
           ["passage", "claim", "narrative_description"],
           ["evidence_based_interpretation", "source_boundary_assessment"]),
        _g("evaluate_interpretive_conclusion", "ambiguous", [3, 4],
           ["passage_with_context", "multiple_passages"],
           ["claim", "comparative_passages"],
           ["evidence_based_interpretation", "source_boundary_assessment"]),
        _g("evaluate_cross_chapter_conclusion", "ambiguous", [3, 4],
           ["multiple_passages", "chapter_context"],
           ["claim", "comparative_passages"],
           ["evidence_based_interpretation", "source_boundary_assessment"]),
    ],
    "TP-10-006": [
        _g("explain_simple_relationship", "normal", [2, 3],
           ["single_episode", "passage_with_context"],
           ["passage", "narrative_description", "comparative_passages"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("explain_three_element_relationship", "normal", [3, 4],
           ["multiple_episodes", "chapter_context"],
           ["narrative_description", "comparative_passages"],
           ["structured_explanation", "evidence_based_interpretation"]),
        _g("explain_cross_chapter_relationship", "cross_chapter", [3, 4],
           ["multiple_passages", "chapter_context"],
           ["comparative_passages", "narrative_description"],
           ["evidence_based_interpretation", "synthesis"]),
        _g("explain_book_wide_relationship", "book_wide", [3, 4],
           ["book_wide", "multiple_episodes"],
           ["comparative_passages", "narrative_description"],
           ["evidence_based_interpretation", "synthesis"]),
    ],
}


# =============================================================================
# Cognitive-operation resolution
# =============================================================================
_PUNCT = " \t\n.,;:!?()[]{}\"'\u2018\u2019\u201c\u201d"


def _first_word(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        return ""
    return name.strip().split()[0].strip(_PUNCT).lower()


def extract_operation_from_name(name: str) -> Optional[str]:
    return VERB_ALIASES.get(_first_word(name))


def resolve_cognitive_operation(skill: Dict[str, Any]) -> str:
    sid = skill.get("id", "<unknown>")
    ontology = skill.get("ontology")
    if isinstance(ontology, dict) and ontology.get("cognitive_operation"):
        op = ontology["cognitive_operation"]
        if op not in KNOWN_OPERATIONS:
            raise InputValidationError(
                f"Skill {sid}: unknown ontology operation {op!r}")
        return op
    top = skill.get("cognitive_operation")
    if top:
        if top not in KNOWN_OPERATIONS:
            raise InputValidationError(
                f"Skill {sid}: unknown top-level operation {top!r}")
        return top
    extracted = extract_operation_from_name(skill.get("name", ""))
    if extracted:
        return extracted
    raise InputValidationError(
        f"Skill {sid}: cannot resolve cognitive operation from name "
        f"{skill.get('name')!r} or YAML ontology.")


# =============================================================================
# Input loading & validation
# =============================================================================
def load_atomic_skills(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise InputValidationError(f"Input file does not exist: {path}")
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise InputValidationError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise InputValidationError(
            f"Input YAML root must be a mapping, got {type(data).__name__}")
    return data


def validate_input_schema(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    skills = data.get("skills")
    if not isinstance(skills, list) or not skills:
        raise InputValidationError("'skills' must be a non-empty list.")

    seen: set = set()
    for idx, sk in enumerate(skills):
        if not isinstance(sk, dict):
            raise InputValidationError(f"Skill #{idx} is not a mapping.")
        for field in ("id", "name", "description", "category", "difficulty"):
            v = sk.get(field)
            if not isinstance(v, str) or not v.strip():
                raise InputValidationError(
                    f"Skill #{idx} missing non-empty string field {field!r}.")
        sid = sk["id"]
        if sid in seen:
            raise InputValidationError(f"Duplicate skill id: {sid!r}.")
        seen.add(sid)
        if sk["category"] not in VALID_CATEGORIES:
            raise InputValidationError(
                f"Skill {sid}: invalid category {sk['category']!r}.")
        if sk["difficulty"] not in DIFFICULTY_CEILING:
            raise InputValidationError(
                f"Skill {sid}: invalid difficulty {sk['difficulty']!r}.")

        pre = sk.get("prerequisites")
        if pre is not None:
            if not isinstance(pre, list):
                raise InputValidationError(
                    f"Skill {sid}: prerequisites must be a list.")
            pseen: set = set()
            for p in pre:
                if not isinstance(p, str) or not p:
                    raise InputValidationError(
                        f"Skill {sid}: prerequisite {p!r} not a string.")
                if p in pseen:
                    raise InputValidationError(
                        f"Skill {sid}: duplicate prerequisite {p!r}.")
                pseen.add(p)

    # Cross-reference prerequisites
    ids = {s["id"] for s in skills}
    for sk in skills:
        for p in sk.get("prerequisites") or []:
            if p not in ids:
                raise InputValidationError(
                    f"Skill {sk['id']}: prerequisite {p!r} not a known skill.")

    # Detect prerequisite cycles
    _check_cycles(skills)
    return skills


def _check_cycles(skills: List[Dict[str, Any]]) -> None:
    graph: Dict[str, List[str]] = {s["id"]: list(s.get("prerequisites") or [])
                                    for s in skills}
    WHITE, GRAY, BLACK = 0, 1, 2
    colour = {sid: WHITE for sid in graph}

    def dfs(node: str, stack: List[str]) -> None:
        colour[node] = GRAY
        stack.append(node)
        for nxt in graph.get(node, []):
            if colour[nxt] == GRAY:
                cycle = " -> ".join(stack + [nxt])
                raise InputValidationError(
                    f"Circular prerequisite dependency: {cycle}")
            if colour[nxt] == WHITE:
                dfs(nxt, stack)
        stack.pop()
        colour[node] = BLACK

    for sid in graph:
        if colour[sid] == WHITE:
            dfs(sid, [])


# =============================================================================
# Profile validation
# =============================================================================
def validate_profiles(
    skills: List[Dict[str, Any]],
    profiles: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    profiles = profiles or SKILL_PROFILES

    skill_ids = {s["id"] for s in skills}
    profile_ids = set(profiles.keys())

    missing = skill_ids - profile_ids
    extra = profile_ids - skill_ids
    if missing:
        raise ProfileValidationError(
            f"Missing profiles for: {sorted(missing)}")
    if extra:
        raise ProfileValidationError(
            f"Unexpected profiles for: {sorted(extra)}")

    for sk in skills:
        sid = sk["id"]
        ceiling = DIFFICULTY_CEILING[sk["difficulty"]]
        goals = profiles[sid]
        if not isinstance(goals, list) or not goals:
            raise ProfileValidationError(f"Skill {sid}: empty profile.")

        seen_goal_names: set = set()
        for gi, goal in enumerate(goals):
            _validate_goal(sid, gi, goal, ceiling, seen_goal_names)

    return profiles


def _validate_goal(
    sid: str, gi: int, goal: Dict[str, Any],
    ceiling: int, seen_names: set,
) -> None:
    name = goal.get("name")
    if not isinstance(name, str) or not name:
        raise ProfileValidationError(f"Skill {sid} goal {gi}: missing name.")
    if name in seen_names:
        raise ProfileValidationError(
            f"Skill {sid} goal {gi}: duplicate goal name {name!r}.")
    seen_names.add(name)

    if goal.get("scenario") not in VALID_SCENARIOS:
        raise ProfileValidationError(
            f"Skill {sid} goal {name!r}: invalid scenario "
            f"{goal.get('scenario')!r}.")

    diffs = goal.get("difficulties")
    if not isinstance(diffs, tuple) or not diffs:
        raise ProfileValidationError(
            f"Skill {sid} goal {name!r}: difficulties must be a non-empty tuple.")
    for d in diffs:
        if not isinstance(d, int) or not 1 <= d <= 4:
            raise ProfileValidationError(
                f"Skill {sid} goal {name!r}: difficulty {d!r} not in 1..4.")
        if d > ceiling:
            raise ProfileValidationError(
                f"Skill {sid} goal {name!r}: difficulty {d} exceeds skill "
                f"ceiling {ceiling} (skill is {sid}).")

    scopes = goal.get("scopes")
    if not isinstance(scopes, tuple) or not scopes:
        raise ProfileValidationError(
            f"Skill {sid} goal {name!r}: scopes must be non-empty.")
    for sc in scopes:
        if sc not in VALID_SCOPES:
            raise ProfileValidationError(
                f"Skill {sid} goal {name!r}: invalid scope {sc!r}.")

    ins = goal.get("inputs")
    if not isinstance(ins, tuple) or not ins:
        raise ProfileValidationError(
            f"Skill {sid} goal {name!r}: inputs must be non-empty.")
    for i in ins:
        if i not in INPUT_TYPES:
            raise ProfileValidationError(
                f"Skill {sid} goal {name!r}: invalid input {i!r}.")

    outs = goal.get("outputs")
    if not isinstance(outs, tuple) or not outs:
        raise ProfileValidationError(
            f"Skill {sid} goal {name!r}: outputs must be non-empty.")
    for o in outs:
        if o not in OUTPUT_TYPES:
            raise ProfileValidationError(
                f"Skill {sid} goal {name!r}: invalid output {o!r}.")


# =============================================================================
# Candidate enumeration + stratified selection
# =============================================================================
def enumerate_goal_combinations(
    goal: Dict[str, Any],
) -> List[Tuple[str, str, str, int]]:
    """Return list of (scope, input, output, diff) — one per Cartesian tuple."""
    return list(itertools.product(
        goal["scopes"], goal["inputs"], goal["outputs"], goal["difficulties"],
    ))


def stratified_order(
    combos: List[Tuple[str, str, str, int]],
    goal: Dict[str, Any],
) -> List[Tuple[str, str, str, int]]:
    """Deficit-based greedy ordering of a goal's combinations.

    At each step, choose the remaining combo whose values have been
    used the fewest times across the four dimensions. Ties broken by
    original position (deterministic). This yields a round-robin-like
    sequence that balances every dimension across any prefix.
    """
    dims = [list(goal["scopes"]), list(goal["inputs"]),
            list(goal["outputs"]), list(goal["difficulties"])]

    used = [Counter() for _ in dims]
    remaining = list(range(len(combos)))
    ordered: List[Tuple[str, str, str, int]] = []

    while remaining:
        best_idx: Optional[int] = None
        best_score: Optional[int] = None
        for idx in remaining:
            combo = combos[idx]
            score = sum(used[d][combo[d]] for d in range(4))
            if best_score is None or score < best_score or (
                score == best_score and (best_idx is None or idx < best_idx)
            ):
                best_score = score
                best_idx = idx
        assert best_idx is not None
        chosen = combos[best_idx]
        ordered.append(chosen)
        for d in range(4):
            used[d][chosen[d]] += 1
        remaining.remove(best_idx)

    return ordered


def distribute_across_goals(
    goal_capacities: List[int], target: int, skill_id: str,
) -> List[int]:
    """Round-robin allocation across goals, respecting each goal's capacity.

    Returns a list of per-goal row counts that sum to `target`.
    """
    n = len(goal_capacities)
    if sum(goal_capacities) < target:
        raise CapacityError(
            f"Skill {skill_id}: only {sum(goal_capacities)} unique "
            f"combinations available across {n} goals; {target} required.")

    alloc = [0] * n
    exhausted = [cap == 0 for cap in goal_capacities]
    remaining = target

    while remaining > 0:
        progressed = False
        for gi in range(n):
            if remaining <= 0:
                break
            if exhausted[gi]:
                continue
            if alloc[gi] >= goal_capacities[gi]:
                exhausted[gi] = True
                continue
            alloc[gi] += 1
            remaining -= 1
            progressed = True
        if not progressed:
            raise CapacityError(
                f"Skill {skill_id}: could not allocate {target} rows "
                f"across goals (capacity exhausted).")
    return alloc


# =============================================================================
# Row construction
# =============================================================================
def _source_policy_for(category: str) -> str:
    if category == "contextual_reference":
        return "primary_with_supporting_context"
    return "primary_only"


def _supporting_sources_for(category: str) -> List[str]:
    if category == "contextual_reference":
        return list(SUPPORTING_SOURCES)
    return []


def build_row(
    skill: Dict[str, Any],
    operation: str,
    goal: Dict[str, Any],
    combo: Tuple[str, str, str, int],
    row_id: str,
) -> Dict[str, Any]:
    scope, inp, outp, diff = combo
    category = skill["category"]

    return {
        "id": row_id,
        "skill": skill["id"],
        "capability": "-".join(skill["id"].split("-")[:2]),
        "skill_name": skill["name"],
        "skill_category": category,
        "skill_level": skill["difficulty"],
        "cognitive_operation": operation,
        "coverage_goal": goal["name"],
        "primary_source": PRIMARY_SOURCE,
        "source_scope": scope,
        "evidence_focus": EVIDENCE_FOCUS_BY_CATEGORY[category],
        "evidence_granularity": EVIDENCE_GRANULARITY_BY_SCOPE[scope],
        "source_reference_required": True,
        "source_locator_status": "pending_source_mapping",
        "source_reference_note": (
            "Chapter and passage locators to be assigned during source "
            "mapping using the selected edition of Autobiography of a Yogi."
        ),
        "supporting_sources_allowed": _supporting_sources_for(category),
        "input_type": inp,
        "output_type": outp,
        "question_form": QUESTION_FORM_BY_INPUT[inp],
        "answer_form": ANSWER_FORM_BY_OUTPUT[outp],
        "scenario": goal["scenario"],
        "difficulty": diff,
        "priority": "high" if diff >= 4 else ("medium" if diff == 3 else "low"),
        "source_policy": _source_policy_for(category),
    }


def generate_rows_for_skill(
    skill: Dict[str, Any],
    goal_list: List[Dict[str, Any]],
    target: int,
    start_counter: int,
) -> List[Dict[str, Any]]:
    sid = skill["id"]
    operation = resolve_cognitive_operation(skill)

    ordered_per_goal: List[List[Tuple[str, str, str, int]]] = []
    capacities: List[int] = []
    for goal in goal_list:
        combos = enumerate_goal_combinations(goal)
        ordered = stratified_order(combos, goal)
        ordered_per_goal.append(ordered)
        capacities.append(len(ordered))

    alloc = distribute_across_goals(capacities, target, sid)

    rows: List[Dict[str, Any]] = []
    counter = start_counter
    for goal, ordered, n in zip(goal_list, ordered_per_goal, alloc):
        for combo in ordered[:n]:
            counter += 1
            row_id = f"{ID_PREFIX}{counter:06d}"
            rows.append(build_row(skill, operation, goal, combo, row_id))
    return rows


# =============================================================================
# Semantic validation — resolves EVERY row against its originating goal
# =============================================================================
def validate_rows(
    rows: List[Dict[str, Any]],
    skills: List[Dict[str, Any]],
    profiles: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    per_skill: Optional[int] = None,
) -> None:
    profiles = profiles or SKILL_PROFILES
    skill_by_id = {s["id"]: s for s in skills}

    seen_ids: set = set()
    seen_keys: set = set()
    counts: Dict[str, int] = {}

    for row in rows:
        rid = row["id"]
        if not isinstance(rid, str) or not rid.startswith(ID_PREFIX):
            raise SemanticValidationError(
                f"Row id {rid!r} does not start with {ID_PREFIX!r}.")
        if rid in seen_ids:
            raise SemanticValidationError(f"Duplicate row id: {rid!r}.")
        seen_ids.add(rid)

        sid = row.get("skill")
        if sid not in skill_by_id:
            raise SemanticValidationError(
                f"Row {rid}: unknown skill {sid!r}.")
        sk = skill_by_id[sid]

        # Metadata consistency
        if row.get("skill_name") != sk["name"]:
            raise SemanticValidationError(
                f"Row {rid}: skill_name does not match input.")
        if row.get("skill_category") != sk["category"]:
            raise SemanticValidationError(
                f"Row {rid}: skill_category does not match input.")
        if row.get("skill_level") != sk["difficulty"]:
            raise SemanticValidationError(
                f"Row {rid}: skill_level does not match input.")

        # Originating goal
        goal = _find_goal(profiles[sid], row.get("coverage_goal"), rid)

        # Scenario must match exactly
        if row.get("scenario") != goal["scenario"]:
            raise SemanticValidationError(
                f"Row {rid}: scenario {row.get('scenario')!r} != goal "
                f"{goal['scenario']!r}.")

        # Difficulty in goal's list AND ≤ ceiling
        diff = row.get("difficulty")
        if diff not in goal["difficulties"]:
            raise SemanticValidationError(
                f"Row {rid}: difficulty {diff!r} not in goal "
                f"{goal['difficulties']!r}.")
        if diff > DIFFICULTY_CEILING[sk["difficulty"]]:
            raise SemanticValidationError(
                f"Row {rid}: difficulty {diff} exceeds ceiling "
                f"{DIFFICULTY_CEILING[sk['difficulty']]}.")

        # Scope, input, output must be allowed by THIS goal
        if row.get("source_scope") not in goal["scopes"]:
            raise SemanticValidationError(
                f"Row {rid}: source_scope {row.get('source_scope')!r} "
                f"not in goal {goal['name']!r}.")
        if row.get("input_type") not in goal["inputs"]:
            raise SemanticValidationError(
                f"Row {rid}: input_type {row.get('input_type')!r} "
                f"not in goal {goal['name']!r}.")
        if row.get("output_type") not in goal["outputs"]:
            raise SemanticValidationError(
                f"Row {rid}: output_type {row.get('output_type')!r} "
                f"not in goal {goal['name']!r}.")

        # Cognitive operation
        expected_op = resolve_cognitive_operation(sk)
        if row.get("cognitive_operation") != expected_op:
            raise SemanticValidationError(
                f"Row {rid}: cognitive_operation does not match "
                f"skill operation.")

        # Evidence focus / granularity
        expected_focus = EVIDENCE_FOCUS_BY_CATEGORY[sk["category"]]
        if row.get("evidence_focus") != expected_focus:
            raise SemanticValidationError(
                f"Row {rid}: evidence_focus != {expected_focus!r}.")
        expected_gran = EVIDENCE_GRANULARITY_BY_SCOPE[row["source_scope"]]
        if row.get("evidence_granularity") != expected_gran:
            raise SemanticValidationError(
                f"Row {rid}: evidence_granularity != {expected_gran!r}.")

        # Question / answer forms
        expected_qf = QUESTION_FORM_BY_INPUT[row["input_type"]]
        if row.get("question_form") != expected_qf:
            raise SemanticValidationError(
                f"Row {rid}: question_form != {expected_qf!r}.")
        expected_af = ANSWER_FORM_BY_OUTPUT[row["output_type"]]
        if row.get("answer_form") != expected_af:
            raise SemanticValidationError(
                f"Row {rid}: answer_form != {expected_af!r}.")

        # Source policy
        expected_policy = _source_policy_for(sk["category"])
        if row.get("source_policy") != expected_policy:
            raise SemanticValidationError(
                f"Row {rid}: source_policy != {expected_policy!r}.")
        expected_supporting = _supporting_sources_for(sk["category"])
        if sorted(row.get("supporting_sources_allowed") or []) != sorted(
                expected_supporting):
            raise SemanticValidationError(
                f"Row {rid}: supporting_sources_allowed does not match.")
        for src in row.get("supporting_sources_allowed") or []:
            if src not in SUPPORTING_SOURCES:
                raise SemanticValidationError(
                    f"Row {rid}: source {src!r} not whitelisted.")

        # Primary source
        if row.get("primary_source") != PRIMARY_SOURCE:
            raise SemanticValidationError(
                f"Row {rid}: primary_source != {PRIMARY_SOURCE!r}.")

        # Locator status
        if row.get("source_locator_status") != "pending_source_mapping":
            raise SemanticValidationError(
                f"Row {rid}: source_locator_status is not pending.")
        if "source_locator" in row:
            raise SemanticValidationError(
                f"Row {rid}: contains fabricated source_locator field.")

        # Priority consistency
        expected_pri = ("high" if diff >= 4 else
                        "medium" if diff == 3 else "low")
        if row.get("priority") != expected_pri:
            raise SemanticValidationError(
                f"Row {rid}: priority != {expected_pri!r}.")

        # Duplicate combination
        key = (sid, row["coverage_goal"], row["source_scope"],
               row["input_type"], row["output_type"], diff,
               row["scenario"])
        if key in seen_keys:
            raise SemanticValidationError(
                f"Row {rid}: duplicate combination {key!r}.")
        seen_keys.add(key)

        counts[sid] = counts.get(sid, 0) + 1

    if per_skill is not None:
        for sk in skills:
            if counts.get(sk["id"], 0) != per_skill:
                raise SemanticValidationError(
                    f"Skill {sk['id']} has {counts.get(sk['id'], 0)} "
                    f"rows; expected {per_skill}.")


def _find_goal(
    goals: List[Dict[str, Any]], name: Any, rid: str,
) -> Dict[str, Any]:
    for g in goals:
        if g["name"] == name:
            return g
    raise SemanticValidationError(
        f"Row {rid}: coverage_goal {name!r} not in skill profile.")


# =============================================================================
# Output-schema validation
# =============================================================================
REQUIRED_ROW_FIELDS: Dict[str, type] = {
    "id": str,
    "skill": str,
    "capability": str,
    "skill_name": str,
    "skill_category": str,
    "skill_level": str,
    "cognitive_operation": str,
    "coverage_goal": str,
    "primary_source": str,
    "source_scope": str,
    "evidence_focus": str,
    "evidence_granularity": str,
    "source_reference_required": bool,
    "source_locator_status": str,
    "source_reference_note": str,
    "supporting_sources_allowed": list,
    "input_type": str,
    "output_type": str,
    "question_form": str,
    "answer_form": str,
    "scenario": str,
    "difficulty": int,
    "priority": str,
    "source_policy": str,
}


def validate_output(data: Any) -> None:
    if not isinstance(data, dict):
        raise OutputValidationError("Output root must be a mapping.")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise OutputValidationError(
            f"schema_version must be {SCHEMA_VERSION!r}.")
    coverage = data.get("coverage")
    if not isinstance(coverage, list) or not coverage:
        raise OutputValidationError("coverage must be a non-empty list.")
    for i, row in enumerate(coverage):
        if not isinstance(row, dict):
            raise OutputValidationError(f"Row #{i} is not a mapping.")
        for field, typ in REQUIRED_ROW_FIELDS.items():
            if field not in row:
                raise OutputValidationError(
                    f"Row #{i} missing required field {field!r}.")
            if not isinstance(row[field], typ):
                raise OutputValidationError(
                    f"Row #{i} field {field!r} has type "
                    f"{type(row[field]).__name__}, expected {typ.__name__}.")
        if row["primary_source"] != PRIMARY_SOURCE:
            raise OutputValidationError(
                f"Row #{i} primary_source != {PRIMARY_SOURCE!r}.")
        if not row["id"].startswith(ID_PREFIX):
            raise OutputValidationError(
                f"Row #{i} id does not start with {ID_PREFIX!r}.")
        if row["source_locator_status"] != "pending_source_mapping":
            raise OutputValidationError(
                f"Row #{i} source_locator_status is not pending.")


# =============================================================================
# YAML serialisation — atomic, alias-free
# =============================================================================
class _NoAliasDumper(yaml.SafeDumper):
    def ignore_aliases(self, data: Any) -> bool:
        return True


def write_yaml_atomic(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            yaml.dump(
                data, fh, Dumper=_NoAliasDumper,
                sort_keys=False, allow_unicode=True,
                width=120, default_flow_style=False,
            )
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


# =============================================================================
# Top-level generation
# =============================================================================
def generate_matrix(
    skills_data: Dict[str, Any],
    per_skill: int,
    profiles: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    skill_filter: Optional[str] = None,
) -> Dict[str, Any]:
    if per_skill <= 0:
        raise GenMatrixError(f"per_skill must be positive, got {per_skill}.")

    skills = validate_input_schema(skills_data)
    profiles = validate_profiles(skills, profiles)

    if skill_filter:
        skills = [s for s in skills if s["id"] == skill_filter]
        if not skills:
            raise InputValidationError(
                f"Requested skill id {skill_filter!r} not found.")

    rows: List[Dict[str, Any]] = []
    counter = 0
    for skill in skills:
        skill_rows = generate_rows_for_skill(
            skill, profiles[skill["id"]], per_skill, counter)
        counter += len(skill_rows)
        rows.extend(skill_rows)

    validate_rows(rows, validate_input_schema(skills_data)
                  if not skill_filter else skills,
                  profiles, per_skill=per_skill)

    return {"schema_version": SCHEMA_VERSION, "coverage": rows}


# =============================================================================
# Self-test: mutation-based validator check
# =============================================================================
def run_self_test(matrix: Dict[str, Any], skills_data: Dict[str, Any]) -> None:
    """Mutate rows and confirm the validator rejects each mutation."""
    skills = validate_input_schema(skills_data)
    base_rows = matrix["coverage"]
    sample = copy.deepcopy(base_rows[0])

    mutations = [
        ("scenario_invalid", lambda r: r.__setitem__("scenario", "bogus")),
        ("scenario_wrong", lambda r: r.__setitem__("scenario", "ambiguous")
            if r.get("scenario") != "ambiguous"
            else r.__setitem__("scenario", "normal")),
        ("difficulty_wrong", lambda r: r.__setitem__(
            "difficulty", (r["difficulty"] % 4) + 1)),
        ("source_scope_wrong", lambda r: r.__setitem__(
            "source_scope", "book_wide" if r["source_scope"] != "book_wide"
            else "single_passage")),
        ("input_type_wrong", lambda r: r.__setitem__(
            "input_type", "timeline" if r["input_type"] != "timeline"
            else "passage")),
        ("output_type_wrong", lambda r: r.__setitem__(
            "output_type", "synthesis" if r["output_type"] != "synthesis"
            else "structured_explanation")),
        ("cognitive_op_wrong", lambda r: r.__setitem__(
            "cognitive_operation", "Evaluate")),
        ("skill_name_wrong", lambda r: r.__setitem__("skill_name", "X")),
        ("skill_category_wrong", lambda r: r.__setitem__(
            "skill_category", "philosophy")),
        ("source_policy_wrong", lambda r: r.__setitem__(
            "source_policy", "primary_only"
            if r["source_policy"] == "primary_with_supporting_context"
            else "primary_with_supporting_context")),
        ("source_locator_inserted", lambda r: r.__setitem__(
            "source_locator", "ch1")),
        ("source_locator_status_wrong", lambda r: r.__setitem__(
            "source_locator_status", "mapped")),
        ("question_form_wrong", lambda r: r.__setitem__(
            "question_form", "contextual_question"
            if r["question_form"] != "contextual_question"
            else "entity_question")),
        ("answer_form_wrong", lambda r: r.__setitem__(
            "answer_form", "short_answer"
            if r["answer_form"] != "short_answer"
            else "structured_answer")),
        ("evidence_focus_wrong", lambda r: r.__setitem__(
            "evidence_focus", "synthesis"
            if r["evidence_focus"] != "synthesis" else "temporal")),
        ("evidence_granularity_wrong", lambda r: r.__setitem__(
            "evidence_granularity", "book"
            if r["evidence_granularity"] != "book" else "passage")),
        ("skill_id_unknown", lambda r: r.__setitem__("skill", "TP-99-999")),
        ("missing_field", lambda r: r.pop("primary_source", None)),
        ("duplicate_id", None),  # handled specially below
    ]

    failures: List[str] = []
    for name, mutate in mutations:
        if name == "duplicate_id":
            bad_rows = [sample, copy.deepcopy(sample)]
            try:
                validate_rows(bad_rows, skills, None, per_skill=None)
                failures.append(f"{name}: validator accepted duplicate id")
            except SemanticValidationError:
                pass
            continue
        bad = copy.deepcopy(sample)
        mutate(bad)
        try:
            validate_rows([bad], skills, None, per_skill=None)
            failures.append(f"{name}: validator accepted mutation")
        except SemanticValidationError:
            pass
        except Exception as exc:
            failures.append(f"{name}: unexpected exception {exc!r}")

    # Valid row must pass
    try:
        validate_rows([copy.deepcopy(sample)], skills, None, per_skill=None)
    except SemanticValidationError as exc:
        failures.append(f"validator false-rejected valid row: {exc}")

    if failures:
        raise GenMatrixError(
            "Self-test failures:\n  " + "\n  ".join(failures))
    logger.info("Self-test passed: %d mutations rejected, valid row accepted.",
                len(mutations))


# =============================================================================
# CLI
# =============================================================================
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gen_matrix.py",
        description="Generate the Tiny Poppy coverage matrix for "
                    "Autobiography of a Yogi.")
    p.add_argument("--input", type=Path, default=Path("atomic_skills.yaml"))
    p.add_argument("--output", type=Path, default=Path("coverage_matrix.yaml"))
    p.add_argument("--per-skill", type=int, default=30)
    p.add_argument("--seed", type=int, default=0,
                   help="Reserved for future randomised tie-breaking. "
                        "Current algorithm is deterministic.")
    p.add_argument("--profiles", type=Path, default=None,
                   help="Optional YAML file overriding embedded profiles.")
    p.add_argument("--skill-id", type=str, default=None,
                   help="Generate only for this skill id.")
    p.add_argument("--validate-only", action="store_true",
                   help="Generate and validate in memory; skip writing.")
    p.add_argument("--self-test", action="store_true",
                   help="Run mutation tests after generation.")
    p.add_argument("--verbose", "-v", action="store_true")
    return p


def _load_profiles_from_file(path: Path) -> Dict[str, List[Dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict) or "profiles" not in data:
        raise ProfileValidationError(
            f"Profiles file {path} must be a mapping with a 'profiles' key.")
    raw = data["profiles"]
    if not isinstance(raw, dict):
        raise ProfileValidationError("'profiles' must be a mapping of skill id "
                                     "→ list of goals.")
    out: Dict[str, List[Dict[str, Any]]] = {}
    for sid, goals in raw.items():
        if not isinstance(goals, list):
            raise ProfileValidationError(f"Skill {sid}: goals must be a list.")
        out[sid] = [
            _g(g["name"], g["scenario"], g["difficulties"], g["scopes"],
               g["inputs"], g["outputs"])
            for g in goals
        ]
    return out


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stderr)],
    )

    try:
        if args.per_skill <= 0:
            raise GenMatrixError(
                f"--per-skill must be positive, got {args.per_skill}.")
        if args.input.resolve() == args.output.resolve() and not args.validate_only:
            raise GenMatrixError("--input and --output must not be the same file.")

        profiles = (SKILL_PROFILES if args.profiles is None
                    else _load_profiles_from_file(args.profiles))

        logger.info("Loading skills from %s", args.input)
        skills_data = load_atomic_skills(args.input)

        logger.info("Generating %d row(s) per skill (seed=%d).",
                    args.per_skill, args.seed)
        matrix = generate_matrix(
            skills_data, args.per_skill, profiles, args.skill_id)

        validate_output(matrix)
        n_rows = len(matrix["coverage"])
        n_skills = len({r["skill"] for r in matrix["coverage"]})
        logger.info("Generated %d rows across %d skill(s).", n_rows, n_skills)

        if args.self_test:
            logger.info("Running mutation self-test...")
            run_self_test(matrix, skills_data)

        if args.validate_only:
            logger.info("--validate-only: skipping write.")
            return 0

        logger.info("Writing output to %s", args.output)
        write_yaml_atomic(args.output, matrix)
        logger.info("Done. Schema %s, %d rows.", SCHEMA_VERSION, n_rows)
        return 0

    except GenMatrixError as exc:
        logger.error("%s", exc)
        return 2
    except OSError as exc:
        logger.error("I/O error: %s", exc)
        return 3


if __name__ == "__main__":
    sys.exit(main())
