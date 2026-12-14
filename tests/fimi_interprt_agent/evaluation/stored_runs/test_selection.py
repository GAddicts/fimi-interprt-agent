"""Selection keeps every message with a text, each with its one cluster or none."""

import pytest

from nuikit.errors import DataError

from fimi_interprt_agent.evaluation.stored_runs import selection
from fimi_interprt_agent.evaluation.stored_runs.model import Cluster, Message, StoredRun


def _run(*member_lists):
    messages = {
        message_id: Message(message_id, text, f"tr {text}", "tg", "", None)
        for message_id, text in [("m2", "two"), ("m1", "one"), ("m3", " "), ("m4", "x")]
    }
    clusters = tuple(
        Cluster(f"c{n}", n, "", "", "", "", tuple(members), ())
        for n, members in enumerate(member_lists)
    )
    return StoredRun("r", messages, clusters, {}, (), 0)


def test_messages_are_sorted_and_an_empty_text_is_left_out_and_counted():
    exported = selection.export(_run(["m1", "m3"]), text="original")

    assert exported.message_ids == ("m1", "m2", "m4")
    assert exported.cluster_ids == ("c0", None, None)
    assert exported.left_out == 1


def test_translated_choice_writes_the_translations():
    exported = selection.export(_run(["m1"]), text="translated")

    assert exported.texts == ("tr one", "tr two", "tr  ", "tr x")


def test_message_in_two_clusters_is_a_data_error():
    with pytest.raises(DataError, match="m1"):
        selection.export(_run(["m1"], ["m1"]), text="original")


def test_export_keeps_each_messages_source_time_and_url():
    exported = selection.export(_run(["m1"]), text="original")

    assert (exported.sources, exported.times, exported.urls) == (
        ("tg", "tg", "tg"),
        (None, None, None),
        ("", "", ""),
    )
