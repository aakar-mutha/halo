"""Unit tests for Two-Stage ASL Lingo prompt formatting & XML parser."""

from asl_puppet.data.lingo_prompt import (
    build_fluent_messages,
    build_isolated_messages,
    format_lingo_target,
    normalize_gloss_string,
    normalize_nmm_tag,
    parse_lingo_response,
)


def test_format_and_parse_clean_response() -> None:
    target = format_lingo_target("tomorrow store i go", "topic:brow-raise")
    assert target == "<gloss>TOMORROW STORE I GO</gloss>\n<nmm>topic:brow-raise</nmm>"
    parsed = parse_lingo_response(target)
    assert parsed["valid_xml"] is True
    assert parsed["exact_nmm_valid"] is True
    assert parsed["clean_format"] is True
    assert parsed["gloss"] == "TOMORROW STORE I GO"
    assert parsed["nmm"] == "topic:brow-raise"


def test_parse_flags_prose_and_markdown_fences() -> None:
    chatty = "Sure! Here is the translation:\n```xml\n<gloss>WHERE YOU GO</gloss>\n<nmm>wh-q:brow-furrow</nmm>\n```"
    parsed = parse_lingo_response(chatty)
    assert parsed["valid_xml"] is True
    assert parsed["clean_format"] is False
    assert parsed["gloss"] == "WHERE YOU GO"
    assert parsed["nmm"] == "wh-q:brow-furrow"


def test_parse_graceful_fallback_for_base_model() -> None:
    raw = "HELLO WORLD TODAY\nSome explanation"
    parsed = parse_lingo_response(raw)
    assert parsed["valid_xml"] is False
    assert parsed["clean_format"] is False
    assert parsed["gloss"] == ""
    assert parsed["render_gloss"] == "HELLO WORLD TODAY"
    assert parsed["nmm"] == "neutral"


def test_normalize_nmm_variants() -> None:
    assert normalize_nmm_tag("yn-q:brow-raise") == "yn-q:brow-raise"
    assert normalize_nmm_tag("WH-Q:brow-furrow") == "wh-q:brow-furrow"
    assert normalize_nmm_tag("neg:headshake") == "neg:headshake"
    assert normalize_nmm_tag("topic:brow-raise") == "topic:brow-raise"
    assert normalize_nmm_tag("unknown_tag") == "neutral"
    assert normalize_gloss_string("  hello,   world!! ") == "HELLO WORLD"


def test_message_builders() -> None:
    fm = build_fluent_messages("Where do you live?")
    assert len(fm) == 2 and fm[0]["role"] == "system" and "Where do you live?" in fm[1]["content"]
    im = build_isolated_messages("apple")
    assert len(im) == 2 and "apple" in im[1]["content"]
