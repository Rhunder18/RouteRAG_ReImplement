"""Unit tests for the tolerant JSON parsing of model output (no model needed)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from routerag.information_extraction.openie_hf_batched import build_messages, parse_extraction  # noqa: E402

GOOD = '{"named_entities": ["aspirin", "stroke"], "triples": [["aspirin", "reduces risk of", "stroke"]]}'


def test_valid_json():
    entities, triples, how = parse_extraction(GOOD)
    assert how == "json"
    assert entities == ["aspirin", "stroke"]
    assert triples == [["aspirin", "reduces risk of", "stroke"]]


def test_code_fence_and_chatter():
    entities, triples, how = parse_extraction("Here you go:\n```json\n" + GOOD + "\n```\nHope this helps")
    assert how == "json" and len(triples) == 1 and entities == ["aspirin", "stroke"]


def test_truncated_output_keeps_complete_triples():
    text = ('{"named_entities": ["aspirin", "stroke", "bleeding"], "triples": [["aspirin", "reduces risk of", "stroke"], '
            '["aspirin", "increases", "bleeding"], ["aspirin", "was giv')
    entities, triples, how = parse_extraction(text)
    assert how == "repaired"
    assert triples == [["aspirin", "reduces risk of", "stroke"], ["aspirin", "increases", "bleeding"]]
    assert "bleeding" in entities


def test_bad_triples_are_dropped_and_deduplicated():
    text = ('{"named_entities": ["A", "a", ""], "triples": [["A", "r", "B"], ["a", "R", "b"], ["A", "", "B"], '
            '["A", "is", "A"], ["only", "two"], [1, "binds", "B"]]}')
    entities, triples, how = parse_extraction(text)
    assert entities == ["A"]
    assert triples == [["A", "r", "B"], ["1", "binds", "B"]]


def test_entities_fall_back_to_triple_arguments():
    entities, triples, _ = parse_extraction('{"triples": [["IL-6", "is elevated in", "sepsis"]]}')
    assert entities == ["IL-6", "sepsis"]


def test_garbage_is_failed():
    assert parse_extraction("I cannot help with that.") == ([], [], "failed")
    assert parse_extraction("") == ([], [], "failed")
    assert parse_extraction('{"named_entities": ["x"], "triples": []}')[2] == "failed"


def test_prompt_structure():
    messages = build_messages("Some passage.", max_triples=7)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert "at most 7 triples" in messages[0]["content"]
    assert messages[-1]["content"] == "Some passage."
    entities, triples, how = parse_extraction(messages[2]["content"])
    assert how == "json" and len(triples) == 7


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
