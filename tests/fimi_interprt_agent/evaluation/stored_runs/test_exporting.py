"""An exported stored run's manifest names the source, time and url columns it wrote."""

from datetime import UTC, datetime

import numpy as np
import pyarrow.parquet as pq

from fimi_interprt_agent.evaluation.stored_runs import exporting
from fimi_interprt_agent.evaluation.stored_runs.selection import Export
from fimi_interprt_agent.pipeline.inputs.manifests import loading


def test_written_manifest_names_source_time_and_url_columns_that_hold_them(
    tmp_path,
):
    time = datetime(2026, 12, 1, tzinfo=UTC)
    exported = Export(
        run_id="r",
        message_ids=("m1",),
        texts=("x",),
        cluster_ids=(None,),
        sources=("chan",),
        times=(time,),
        urls=("https://t.me/chan/1",),
        clusters=(),
        left_out=0,
    )

    path = exporting.write(
        exported, np.ones((1, 2), np.float32), tmp_path, model="m", revision="r"
    )

    messages = loading.read(path, root=tmp_path).messages
    row = pq.read_table(messages.path).to_pylist()[0]
    assert (
        row[messages.source_column or ""],
        row[messages.time_column or ""],
        row[messages.url_column or ""],
    ) == ("chan", time, "https://t.me/chan/1")
