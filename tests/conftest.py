from __future__ import annotations

import pytest

from bankbot.config import REPO_ROOT
from bankbot.rag import BM25Retriever, load_kb
from bankbot.tools import build_registry


@pytest.fixture(scope="session")
def chunks():
    return load_kb(REPO_ROOT / "data" / "kb")


@pytest.fixture(scope="session")
def retriever(chunks):
    return BM25Retriever(chunks)


@pytest.fixture()
def registry(retriever):
    return build_registry(retriever)
