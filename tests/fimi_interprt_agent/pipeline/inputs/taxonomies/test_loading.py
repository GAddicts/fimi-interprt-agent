"""A taxonomy loads only with unique unreserved ids, no topic `other`, known keys."""

import pytest

from nuikit.errors import DataError

from fimi_interprt_agent.pipeline.inputs.taxonomies import loading

VALID = """\
domain: War in Ukraine.
topics:
  - id: mobilization
    name: Mobilization
    definition: Recruitment portrayed as coercive.
    subtopics:
      - {id: tcc, name: TCC, definition: Street detentions.}
      - {id: law, name: Law, definition: The mobilization law.}
  - id: escalation
    name: Escalation
    definition: Ukraine portrayed as escalating.
noise:
  - {id: sports_news, definition: Scores and match reports.}
"""


def _write(tmp_path, text):
    path = tmp_path / "taxonomy.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_valid_taxonomy_loads_with_its_topics_subtopics_and_noise(tmp_path):
    taxonomy = loading.load(_write(tmp_path, VALID))

    assert [t.id for t in taxonomy.topics] == ["mobilization", "escalation"]
    assert [s.id for s in taxonomy.topics[0].subtopics] == ["tcc", "law"]
    assert [n.id for n in taxonomy.noise] == ["sports_news"]


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("id: escalation", "id: mobilization", "repeat the ids mobilization"),
        ("id: law", "id: tcc", "subtopics of topic mobilization repeat"),
        ("id: escalation", "id: Other", "reserved ids Other"),
        ("id: sports_news", "id: NONE", "reserved ids NONE"),
        ("name: Escalation", "name: OTHER", "escalation is named OTHER"),
        ("domain:", "region:", "region: Extra inputs are not permitted"),
    ],
)
def test_invalid_taxonomy_raises_data_error_naming_the_problem(
    tmp_path, old, new, message
):
    path = _write(tmp_path, VALID.replace(old, new))

    with pytest.raises(DataError, match=message):
        loading.load(path)


def test_missing_taxonomy_file_raises_data_error(tmp_path):
    with pytest.raises(DataError, match="cannot read the taxonomy"):
        loading.load(tmp_path / "absent.yaml")
