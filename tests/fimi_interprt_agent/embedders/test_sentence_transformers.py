"""`sentence_transformers` embedder: builds without loading, at a pinned revision."""

import re

import pytest
from pydantic import ValidationError

from fimi_interprt_agent.embedders.base import EmbedderFactory


def test_embedder_builds_without_loading_its_model():
    # A model that exists nowhere: loading it would fail.
    embedder = EmbedderFactory.from_config(
        {"kind": "sentence_transformers", "model": "nobody/no-such-model"}
    )

    assert embedder.model == "nobody/no-such-model"


def test_default_revision_is_a_commit_sha():
    embedder = EmbedderFactory.from_config({"kind": "sentence_transformers"})

    assert re.fullmatch(r"[0-9a-f]{40}", embedder.revision)


def test_branch_name_as_revision_is_refused():
    with pytest.raises(ValidationError):
        EmbedderFactory.from_config(
            {"kind": "sentence_transformers", "revision": "main"}
        )
