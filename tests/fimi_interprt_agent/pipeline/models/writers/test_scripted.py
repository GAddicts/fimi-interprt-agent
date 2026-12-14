"""`scripted` writer: its replies in turn, from the first again, with no tokens."""

from fimi_interprt_agent.pipeline.models.writers.base import WriteRequest, WriterFactory

REQUEST = WriteRequest(system="s", user="u", schema={"type": "object"})


def test_scripted_writer_cycles_its_replies_without_tokens():
    writer = WriterFactory.from_config(
        {"kind": "scripted", "replies": [{"narrative": "a"}, {"narrative": "b"}]}
    )

    written = [writer.write(REQUEST) for _ in range(3)]

    assert [w.data["narrative"] for w in written] == ["a", "b", "a"]
    assert {(w.input_tokens, w.output_tokens) for w in written} == {(0, 0)}
