"""Convert the old pipeline's topics file into this project's taxonomy format.

The old file holds two mappings: `topics`, a topic's name to its definition with
positive and negative examples, and `topics_for_cleaning_with_clustering`, a noise
category's id to a one-line description. The old pipeline and the analysts' reviews
store a topic by its name, so the name is also the topic's id here. A topic's
text is a definition followed by lists of positive and negative examples: the
definition is the text before the first examples heading, the examples the rest.
The old file has no subtopics. A topic named `Other`, in any letter case, is left
out: placement answers `other` itself when a message fits no topic.

The output is checked by loading it as a taxonomy, and written through a `.part`
file. Run it with
`env -u VIRTUAL_ENV uv run python scripts/convert_old_taxonomy.py OLD_FILE OUTPUT`.
"""

import argparse
from pathlib import Path

import yaml

from fimi_interprt_agent.pipeline.inputs.taxonomies import loading
from fimi_interprt_agent.pipeline.inputs.taxonomies.schema import split_examples


def left_out(old: dict[str, dict[str, str]]) -> list[str]:
    """Return the names of the old file's topics the taxonomy leaves out."""
    return [name for name in old["topics"] if name.casefold() == "other"]


def convert(old: dict[str, dict[str, str]]) -> dict[str, object]:
    """Return the taxonomy file's content for the old file's content."""
    skipped = left_out(old)
    topics = []
    for name, text in old["topics"].items():
        if name in skipped:
            continue
        definition, examples = split_examples(text)
        topics.append(
            {"id": name, "name": name, "definition": definition, "examples": examples}
        )
    return {
        "topics": topics,
        "noise": [
            {"id": category, "definition": description.strip()}
            for category, description in old[
                "topics_for_cleaning_with_clustering"
            ].items()
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("old", type=Path, help="the old pipeline's topics.yaml")
    parser.add_argument("output", type=Path, help="the taxonomy file to write")
    args = parser.parse_args()
    old = yaml.safe_load(args.old.read_text(encoding="utf-8"))
    text = yaml.safe_dump(convert(old), allow_unicode=True, sort_keys=False, width=100)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    part = args.output.with_name(args.output.name + ".part")
    part.write_text(text, encoding="utf-8")
    taxonomy = loading.load(part)
    part.replace(args.output)
    print(
        f"wrote {args.output}: {len(taxonomy.topics)} topics, "
        f"{sum(len(t.subtopics) for t in taxonomy.topics)} subtopics, "
        f"{len(taxonomy.noise)} noise categories; left out the topics: "
        f"{', '.join(left_out(old)) or 'none'}"
    )


if __name__ == "__main__":
    main()
