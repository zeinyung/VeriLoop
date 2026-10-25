"""A stale CLI search is actionable without a Python traceback (fake retriever)."""

from typer.testing import CliRunner

from agent.cli import app
from agent.errors import StaleIndexError
from agent.rag import retriever


def test_cli_search_reports_stale_index_without_traceback(monkeypatch) -> None:
    class StaleRetriever:
        def search(self, query: str, k: int):
            raise StaleIndexError("source changed; 请重新索引或直接 read_file")

    monkeypatch.setattr(retriever, "build_retriever", lambda: StaleRetriever())

    result = CliRunner().invoke(app, ["search", "obsolete_symbol"])

    assert result.exit_code == 1
    assert "重新索引" in result.output
    assert "Traceback" not in result.output
