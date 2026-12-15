"""The texts of a run come from the manifest's messages table."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nuikit.errors import DataError

from fimi_interprt_agent.pipeline.inputs.manifests.schema import (
    ClustersPart,
    EmbeddingsPart,
    Manifest,
    MessagesPart,
)
from fimi_interprt_agent.pipeline.steps.sampling import report


def _manifest(tmp_path, text_column):
    path = tmp_path / "messages.parquet"
    pq.write_table(pa.table({"id": ["m1", "m2"], "body": ["hello", None]}), path)
    return Manifest(
        version=1,
        run_id="r",
        messages=MessagesPart(
            path=path, id_column="id", text_column=text_column, cluster_column="c"
        ),
        clusters=ClustersPart(path=path, id_column="id"),
        embeddings=EmbeddingsPart(path=path, model="m", revision="r"),
    )


def test_texts_map_ids_to_text_with_null_as_empty(tmp_path):
    texts = report.read_texts(_manifest(tmp_path, "body"))

    assert texts == {"m1": "hello", "m2": ""}


def test_missing_text_column_is_a_data_error(tmp_path):
    with pytest.raises(DataError, match="column text"):
        report.read_texts(_manifest(tmp_path, "text"))


def test_titles_and_chunk_texts_are_empty_when_the_manifest_names_none(tmp_path):
    manifest = _manifest(tmp_path, "body")

    assert report.read_titles(manifest) == {}
    assert report.read_chunk_texts(manifest) == {}


def test_titles_come_from_the_title_column_a_null_one_empty(tmp_path):
    manifest = _manifest(tmp_path, "body")
    titled = manifest.model_copy(
        update={
            "messages": manifest.messages.model_copy(update={"title_column": "body"})
        }
    )

    assert report.read_titles(titled) == {"m1": "hello", "m2": ""}
