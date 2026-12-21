
#!/usr/bin/env python3
"""
prompt_gen.py
HSP Phase 2 – Generates a canonical DeepSeek prompt
from the Tiny Poppy curriculum YAML.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stderr)],
    )


# ---------------------------------------------------------------------------
# YAML loading
# ---------------------------------------------------------------------------

def load_yaml(file_path: Path) -> Dict[str, Any]:
    """Load and return the YAML document, or exit on failure."""

    if not file_path.exists():
        logger.error("Input file '%s' does not exist.", file_path)
        sys.exit(1)

    try:
        with file_path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)

    except (yaml.YAMLError, OSError) as exc:
        logger.error(
            "Failed to load YAML from '%s': %s",
            file_path,
            exc,
        )
        sys.exit(1)

    if not isinstance(data, dict):
        logger.error(
            "YAML root must be a mapping, got %s.",
            type(data).__name__,
        )
        sys.exit(1)

    logger.info("Loaded YAML from '%s'.", file_path)
    return data


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_curriculum(data: Dict[str, Any]) -> None:
    """Validate the Tiny Poppy curriculum structure."""

    required_keys = {"version", "name", "curriculum"}

    missing = required_keys - data.keys()

    if missing:
        logger.error(
            "Missing top-level keys: %s",
            ", ".join(sorted(missing)),
        )
        sys.exit(1)

    for field in ("version", "name"):
        if not isinstance(data[field], str) or not data[field].strip():
            logger.error("Top-level '%s' must be a non-empty string.", field)
            sys.exit(1)

    if "description" in data:
        if not isinstance(data["description"], str):
            logger.error("Top-level 'description' must be a string.")
            sys.exit(1)

    if not isinstance(data["curriculum"], list):
        logger.error("Top-level 'curriculum' must be a list.")
        sys.exit(1)

    if not data["curriculum"]:
        logger.error("Curriculum must contain at least one capability.")
        sys.exit(1)

    seen_ids = set()

    for idx, item in enumerate(data["curriculum"]):

        if not isinstance(item, dict):
            logger.error("curriculum[%d] is not a mapping.", idx)
            sys.exit(1)

        entry_required = {"id", "name", "description"}
        entry_missing = entry_required - item.keys()

        if entry_missing:
            logger.error(
                "curriculum[%d] is missing fields: %s",
                idx,
                ", ".join(sorted(entry_missing)),
            )
            sys.exit(1)

        for field in entry_required:
            if not isinstance(item[field], str) or not item[field].strip():
                logger.error(
                    "curriculum[%d].%s must be a non-empty string.",
                    idx,
                    field,
                )
                sys.exit(1)

        capability_id = item["id"]

        if capability_id in seen_ids:
            logger.error(
                "Duplicate capability ID detected: %s",
                capability_id,
            )
            sys.exit(1)

        seen_ids.add(capability_id)

    logger.info(
        "Tiny Poppy curriculum contains %d capabilities.",
        len(data["curriculum"]),
    )


# ---------------------------------------------------------------------------
# Capability list generation
# ---------------------------------------------------------------------------

def _build_capability_list(
    curriculum_items: List[Dict[str, Any]]
) -> List[str]:
    """Build the Markdown capability list."""

    lines = []

    for item in curriculum_items:
        lines.append(f"- **{item['id']}**: {item['name']}")
        lines.append(f"  {item['description']}")
        lines.append("")

    return lines


# ---------------------------------------------------------------------------
# Prompt generation
# ---------------------------------------------------------------------------

def generate_prompt(data: Dict[str, Any]) -> str:
    """Generate the complete Tiny Poppy DeepSeek prompt."""

    name = data.get("name", "Tiny Poppy")
    description = data.get("description", "").strip()

    curriculum_items = data["curriculum"]
    capability_lines = _build_capability_list(curriculum_items)

    lines = []

    # -----------------------------------------------------------------------
    # Header
    # -----------------------------------------------------------------------

    lines.append(
        "You are an expert in knowledge engineering, "
        "educational curriculum design and atomic skill decomposition."
    )

    lines.append("")

    lines.append(f"**Project:** {name}")
    lines.append(f"**Description:** {description}")

    lines.append("")

    lines.append("## Primary Knowledge Domain")
    lines.append("")

    lines.append(
        "The primary knowledge domain of Tiny Poppy is "
        "Paramahansa Yogananda's Autobiography of a Yogi."
    )

    lines.append(
        "The objective is to develop comprehensive, "
        "source-grounded understanding of the autobiography."
    )

    lines.append("")

    lines.append("## Supporting Knowledge")
    lines.append("")

    lines.append(
        "Relevant concepts from the Bhagavad Gita, Upanishads "
        "and Kriya Yoga tradition may be used only when they "
        "help explain concepts presented in the autobiography."
    )

    lines.append(
        "These supporting references must not become separate "
        "primary knowledge domains."
    )

    lines.append("")

    lines.append("---")
    lines.append("")

    # -----------------------------------------------------------------------
    # Curriculum
    # -----------------------------------------------------------------------

    lines.append("## Canonical Curriculum")
    lines.append("")

    lines.append(
        "The following curriculum defines the ten knowledge "
        "and comprehension capabilities that Tiny Poppy must develop."
    )

    lines.append("")

    lines.extend(capability_lines)

    lines.append("---")
    lines.append("")

    # -----------------------------------------------------------------------
    # Task
    # -----------------------------------------------------------------------

    lines.append("## Task")
    lines.append("")

    lines.append(
        "For EACH capability in the curriculum, decompose "
        "the capability into a set of atomic learning skills."
    )

    lines.append("")

    lines.append("An atomic skill must satisfy the following conditions:")

    lines.append(
        "- **Atomic:** Represents a fundamental competency "
        "that cannot be meaningfully divided further."
    )

    lines.append(
        "- **Observable:** Its mastery can be demonstrated "
        "through a specific learning task."
    )

    lines.append(
        "- **Measurable:** Its success or failure can be "
        "evaluated using clear criteria."
    )

    lines.append(
        "- **Source-grounded:** Belongs to the knowledge domain "
        "of Autobiography of a Yogi."
    )

    lines.append(
        "- **Reusable:** Can be applied across different "
        "chapters, events, people or concepts within the book."
    )

    lines.append(
        "- **Non-overlapping:** Does not duplicate another "
        "skill within the curriculum."
    )

    lines.append("")

    # -----------------------------------------------------------------------
    # Tiny Poppy domain constraints
    # -----------------------------------------------------------------------

    lines.append("## Knowledge Domain Constraints")
    lines.append("")

    lines.append(
        "1. Keep all skills aligned with the autobiography "
        "as the primary knowledge source."
    )

    lines.append(
        "2. Do not introduce unrelated enterprise, software "
        "engineering, business or general-purpose AI capabilities."
    )

    lines.append(
        "3. Distinguish the author's personal accounts and "
        "testimonies from independently verified historical facts."
    )

    lines.append(
        "4. Do not introduce unsupported historical, scientific "
        "or spiritual claims."
    )

    lines.append(
        "5. Use supporting spiritual traditions only to clarify "
        "concepts already present in the autobiography."
    )

    lines.append(
        "6. Do not turn supporting references into independent "
        "knowledge capabilities."
    )

    lines.append(
        "7. Skills must describe what the model should be able "
        "to understand, identify, explain, compare or interpret."
    )

    lines.append(
        "8. Do not generate factual question-answer examples, "
        "training datasets or sample conversations."
    )

    lines.append(
        "9. Do not invent people, relationships, events, teachings "
        "or chapter references."
    )

    lines.append("")

    # -----------------------------------------------------------------------
    # Output requirements
    # -----------------------------------------------------------------------

    lines.append("## Output Requirements")
    lines.append("")

    lines.append("1. Output ONLY a valid YAML document.")
    lines.append("")

    lines.append("2. Follow this exact structure:")
    lines.append("")

    lines.append("```yaml")
    lines.append("skills:")
    lines.append("  - id: <capability_id>-<three-digit-number>")
    lines.append("    name: <skill_name>")
    lines.append("    description: <concise_one-sentence_description>")
    lines.append("    category: <category>")
    lines.append("    difficulty: beginner | intermediate | advanced")
    lines.append("    prerequisites: []")
    lines.append("```")

    lines.append("")

    lines.append("3. For each capability:")

    lines.append(
        "   - Use the capability's exact ID as the skill ID prefix."
    )

    lines.append(
        "   - Number skills sequentially from 001."
    )

    lines.append(
        "   - Example: TP-01-001, TP-01-002, TP-01-003."
    )

    lines.append(
        "   - Generate at least 3 and at most 10 atomic skills."
    )

    lines.append(
        "   - Assign a suitable lowercase category."
    )

    lines.append(
        "   - Use categories relevant to the capability, "
        "such as narrative, chronology, entity_identification, "
        "source_attribution, event_analysis, spiritual_teachings, "
        "yogic_concepts, philosophy, contextual_reference "
        "and knowledge_synthesis."
    )

    lines.append(
        "   - Set difficulty to beginner, intermediate or advanced."
    )

    lines.append(
        "   - Leave prerequisites as [] unless a clear "
        "and justified prerequisite relationship exists."
    )

    lines.append("")

    lines.append(
        "4. Skill IDs must be unique across the entire output."
    )

    lines.append("")

    lines.append(
        "5. If prerequisites are specified, they must reference "
        "valid skill IDs from the generated skills."
    )

    lines.append("")

    lines.append(
        "6. Every skill must be self-contained, measurable "
        "and logically distinct from other skills."
    )

    lines.append("")

    lines.append(
        "7. Do not generate additional capabilities or modify "
        "the supplied capability definitions."
    )

    lines.append("")

    lines.append(
        "8. Do not include explanations, comments, examples, "
        "prompts or any text outside the YAML document."
    )

    lines.append("")

    # -----------------------------------------------------------------------
    # Quality checklist
    # -----------------------------------------------------------------------

    lines.append("## Quality Checklist")
    lines.append("")

    lines.append(
        "- Every curriculum capability has 3–10 atomic skills."
    )

    lines.append(
        "- Every skill can be assessed through a specific task."
    )

    lines.append(
        "- Skills remain within Tiny Poppy's primary knowledge domain."
    )

    lines.append(
        "- Skills do not introduce unrelated knowledge domains."
    )

    lines.append(
        "- Source attribution and factual accuracy are preserved."
    )

    lines.append(
        "- Supporting spiritual references remain contextual."
    )

    lines.append(
        "- Skills within each capability follow a logical "
        "progression from simple to complex."
    )

    lines.append(
        "- Skill IDs are unique and correctly formatted."
    )

    lines.append(
        "- Prerequisites reference valid skill IDs."
    )

    lines.append(
        "- YAML syntax is valid."
    )

    lines.append("")

    return "\n".join(lines).strip()


# ---------------------------------------------------------------------------
# File writing
# ---------------------------------------------------------------------------

def write_output(output_path: Path, text: str) -> None:
    """Write the generated prompt to the output file."""

    try:
        with output_path.open("w", encoding="utf-8") as fh:
            fh.write(text + "\n")

    except OSError as exc:
        logger.error(
            "Failed to write output to '%s': %s",
            output_path,
            exc,
        )
        sys.exit(1)

    logger.info(
        "Prompt successfully written to '%s'.",
        output_path,
    )


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main() -> None:
    setup_logging()

    parser = argparse.ArgumentParser(
        description=(
            "Generate a Tiny Poppy DeepSeek prompt "
            "from a curriculum YAML."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("curriculum.yaml"),
        help="Input curriculum YAML (default: curriculum.yaml)",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("prompt.txt"),
        help="Output prompt file (default: prompt.txt)",
    )

    args = parser.parse_args()

    logger.info("Starting Tiny Poppy prompt generation.")

    # 1. Load curriculum
    data = load_yaml(args.input)

    # 2. Validate curriculum
    validate_curriculum(data)

    # 3. Generate DeepSeek prompt
    prompt_text = generate_prompt(data)

    # 4. Write prompt
    write_output(args.output, prompt_text)

    logger.info("Tiny Poppy prompt generation completed.")


if __name__ == "__main__":
    main()
