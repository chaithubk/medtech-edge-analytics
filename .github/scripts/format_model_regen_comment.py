#!/usr/bin/env python3
"""
Generate PR comment for model regeneration requirements.

This script generates a formatted GitHub comment with instructions
for model regeneration when model-affecting changes are detected.

Usage:
    python .github/scripts/format_model_regen_comment.py <comma-separated-patterns>

Environment Variables:
    MATCHED_PATTERNS: Comma-separated list of matched patterns

Output:
    Formatted markdown comment for GitHub PR
"""

import sys
import textwrap


def generate_comment(patterns: list[str]) -> str:
    """
    Generate markdown comment for model regeneration.

    Args:
        patterns: List of matched pattern strings

    Returns:
        Formatted markdown comment
    """
    pattern_list = "\n".join(f"  - `{p.strip()}`" for p in patterns)

    comment = f"""⚠️ **Model Regeneration Required**

This PR contains changes to model architecture, features, training logic, or hyperparameters:

{pattern_list}

**Action Required After Merge:**

Start the **Train Sepsis Model** workflow and say what changed. It opens a pull request with the new model and its row in the model history. To train locally instead:

```bash
python src/train_pipeline.py --note "what changed and why"
```

See [model-history.md](docs/model-history.md) for how a version is made and scored."""

    return comment


def main():
    """Main entry point."""
    patterns_input = sys.argv[1] if len(sys.argv) > 1 else ""

    # Parse patterns from comma-separated input
    patterns = [p.strip() for p in patterns_input.split(",") if p.strip()]

    if not patterns:
        print("Error: No patterns provided", file=sys.stderr)
        sys.exit(1)

    comment = generate_comment(patterns)
    print(comment)


if __name__ == "__main__":
    main()
