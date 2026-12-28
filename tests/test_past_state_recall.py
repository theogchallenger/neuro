"""Past-state recall: asking about a superseded value has to work.

These tests fail on 0.3.0 ("Where did Atul live before?" abstains) and pass once recall
matches a historical question on its content words instead of on the word "before".
"""

from pathlib import Path

import pytest

from brain_memory.mcp_server import PersistentNeuroMCP


@pytest.fixture()
def brain(tmp_path: Path) -> PersistentNeuroMCP:
    m = PersistentNeuroMCP(store_path=tmp_path / "neuro.db")
    m.remember("Atul lives in Delhi")
    m.remember("Atul now lives in Bangalore")
    return m


def test_before_question_returns_superseded_value(brain: PersistentNeuroMCP) -> None:
    r = brain.recall("Where did Atul live before?")
    assert r["abstained"] is False
    assert "Delhi" in r["answer"]


def test_previously_phrasing_also_works(brain: PersistentNeuroMCP) -> None:
    r = brain.recall("Where did Atul live previously?")
    assert r["abstained"] is False
    assert "Delhi" in r["answer"]


def test_present_question_still_returns_current_value(brain: PersistentNeuroMCP) -> None:
    r = brain.recall("Where does Atul live now?")
    assert r["abstained"] is False
    assert "Bangalore" in r["answer"]


def test_before_and_now_are_not_confused(brain: PersistentNeuroMCP) -> None:
    before = brain.recall("Where did Atul live before?")
    now = brain.recall("Where does Atul live now?")
    assert "Delhi" in before["answer"] and "Bangalore" not in before["answer"]
    assert "Bangalore" in now["answer"] and "Delhi" not in now["answer"]


def test_naming_the_old_value_still_works(brain: PersistentNeuroMCP) -> None:
    r = brain.recall("Did Atul live in Delhi?")
    assert r["abstained"] is False
    assert "Delhi" in r["answer"]


def test_abstains_when_there_is_no_history(tmp_path: Path) -> None:
    m = PersistentNeuroMCP(store_path=tmp_path / "fresh.db")
    m.remember("Atul lives in Delhi")
    r = m.recall("Where did Atul live before?")
    assert r["abstained"] is True
    assert r["answer"] == ""


def test_abstains_on_unanswerable_question(brain: PersistentNeuroMCP) -> None:
    r = brain.recall("What is Atul's blood group?")
    assert r["abstained"] is True
    assert r["answer"] == ""


def test_past_marker_does_not_answer_a_different_question(brain: PersistentNeuroMCP) -> None:
    # "say" never appears in the stored rows, so this must not fall back to the city fact.
    r = brain.recall("What did Atul say before?")
    assert r["abstained"] is True
