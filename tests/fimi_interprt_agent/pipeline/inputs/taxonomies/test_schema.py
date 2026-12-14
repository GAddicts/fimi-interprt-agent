"""An old topic text splits into its definition and examples at the first heading."""

from fimi_interprt_agent.pipeline.inputs.taxonomies.schema import split_examples


def test_old_topic_text_splits_at_the_first_examples_heading():
    text = (
        "Messages that portray X.\nPositive examples:\n- a\nNegative examples:\n- b\n"
    )

    assert split_examples(text) == (
        "Messages that portray X.",
        "Positive examples:\n- a\nNegative examples:\n- b",
    )


def test_heading_inside_a_line_still_starts_the_examples():
    assert split_examples("Exclude Y.    Negative examples: - b") == (
        "Exclude Y.",
        "Negative examples: - b",
    )


def test_text_without_examples_heading_is_all_definition():
    assert split_examples(" Messages that portray X. ") == (
        "Messages that portray X.",
        "",
    )
