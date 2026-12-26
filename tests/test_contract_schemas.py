"""Schemas come from the pinned contract commit. Needs no network."""

import io
import urllib.error

import pytest

from scripts import contract_schemas

PIN = {
    "contract_repo": "owner/contract",
    "commit_sha": "abc123",
    "schemas": {"medtech/vitals/latest": "schemas/vitals/vitals.schema.json"},
}


@pytest.fixture
def github(monkeypatch, tmp_path):
    """An empty cache and a fake GitHub that gives the queued answers in order."""
    answers, urls = [], []

    def urlopen(url, timeout):
        urls.append(url)
        answer = answers.pop(0)
        if isinstance(answer, int):
            raise urllib.error.HTTPError(url, answer, "error", None, None)
        return io.BytesIO(answer)

    monkeypatch.setattr(contract_schemas.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(contract_schemas.time, "sleep", lambda _: None)
    monkeypatch.setattr(contract_schemas, "CACHE", tmp_path)
    return answers, urls


def test_downloads_the_pinned_commit_once(github, tmp_path):
    answers, urls = github
    answers.append(b'{"type": "object"}')
    assert contract_schemas.cached(PIN) == contract_schemas.cached(PIN) == tmp_path / "abc123"
    assert (
        tmp_path / "abc123" / "vitals" / "vitals.schema.json"
    ).read_bytes() == b'{"type": "object"}'
    assert urls == [
        "https://raw.githubusercontent.com/owner/contract/abc123/schemas/vitals/vitals.schema.json"
    ]


def test_retries_a_short_outage(github):
    answers, urls = github
    answers += [503, 503, b"{}"]
    contract_schemas.cached(PIN)
    assert len(urls) == 3


def test_a_long_outage_fails_with_the_reason(github):
    answers, _ = github
    answers += [503] * (len(contract_schemas.RETRY_DELAYS_S) + 1)
    with pytest.raises(RuntimeError, match="503.*GitHub is not reachable"):
        contract_schemas.cached(PIN)


def test_a_wrong_pin_fails_at_once(github):
    answers, urls = github
    answers.append(404)
    with pytest.raises(RuntimeError, match="check commit_sha"):
        contract_schemas.cached(PIN)
    assert len(urls) == 1


def test_a_broken_download_is_not_kept(github, tmp_path):
    answers, _ = github
    answers.append(b"<html>")
    with pytest.raises(ValueError):
        contract_schemas.cached(PIN)
    assert not list(tmp_path.rglob("*.json"))
