"""Tests for the stdlib-only RTF stripper (.rtf).

Offline: every fixture is a small RTF document assembled inline. Coverage:
text and line-break control words, hex and Unicode escapes (including the
negative ``\\uN`` and the lenient fallback skip), escaped characters, nested
groups, metadata destination groups (fonttbl/colortbl/stylesheet/info and
``\\*``-destinations), unknown control words and junk (lenient, no crash),
newline collapsing, strip, and non-RTF input -> ``ExtractorError``.
"""
import pytest

from rag.indexer.extractors import ExtractorError, extract
from rag.indexer.extractors.rtf import extract_rtf


def test_rtf_basic_text_and_line_breaks():
    assert extract_rtf(rb"{\rtf1\ansi alpha\par beta}") == "alpha\n beta"
    assert extract_rtf(rb"{\rtf1 gamma\line delta}") == "gamma\n delta"
    assert extract_rtf(rb"{\rtf1 col1\tab col2}") == "col1\t col2"  # the space after \tab is text


def test_rtf_unicode_escape_positive():
    # \u1054 followed by the fallback character "Z": Z is consumed, "tail" stays
    assert extract_rtf(rb"{\rtf1 \u1054Ztail}") == chr(1054) + "tail"


def test_rtf_unicode_escape_negative():
    # negative escapes count modulo 65536: \u-1 -> chr(65535)
    assert extract_rtf(rb"{\rtf1 X\u-1}") == "X" + chr(65535)
    assert extract_rtf(rb"{\rtf1 X\u-1000Y}") == "X" + chr(64536)


def test_rtf_unicode_not_swallowing_control_sequences():
    # the character after \uN is skipped only when it is a plain fallback:
    # a following \par must still be parsed as a line break
    assert extract_rtf(rb"{\rtf1 A\u1054\par B}") == "A" + chr(1054) + "\n B"
    # \ul (underline) is an ordinary control word, NOT a \u escape
    assert extract_rtf(rb"{\rtf1 \ul under\ulnone line}") == "under line"


def test_rtf_hex_escapes():
    assert extract_rtf(rb"{\rtf1 caf\'e9 beverage}") == "caf\u00e9 beverage"
    # malformed hex escape: the token is skipped leniently, "zz" stays as text
    assert extract_rtf(rb"{\rtf1 A\'zz B}") == "Azz B"


def test_rtf_escaped_characters():
    rtf = rb"{\rtf1 back\\slash brace\{open\}close nbs\~pace}"
    assert extract_rtf(rtf) == "back\\slash brace{open}close nbs\u00a0pace"


def test_rtf_nested_groups():
    assert extract_rtf(rb"{\rtf1 {inner {deep} text} tail}") == "inner deep text tail"


def test_rtf_destination_groups_skipped():
    rtf = (
        rb"{\rtf1\ansi"
        rb"{\fonttbl{\f0 Arial;}{\f1 Times;}}"
        rb"{\colortbl;\red255;\green0;\blue0;}"
        rb"{\stylesheet{\s1\sb240}}"
        rb"{\info{\title Secret Doc}{\author Someone}}"
        rb"{\*\generator MSWord 16.0}"
        rb"visible body text\par}"
    )
    result = extract_rtf(rtf)
    assert result == "visible body text"
    for junk in ("Arial", "Times", "Secret", "Someone", "MSWord", "sb240", "red255"):
        assert junk not in result


def test_rtf_unknown_control_words_and_junk():
    # unknown control words (with/without parameters) are ignored
    assert extract_rtf(rb"{\rtf1\abc\def123\qxz\par keep}") == "keep"
    # trailing backslash at EOF: no crash
    assert extract_rtf(b"{\\rtf1 tail\\") == "tail"
    # stray closing brace: ignored
    assert extract_rtf(rb"{\rtf1 text}}") == "text"
    # unclosed group at EOF: parsed leniently
    assert extract_rtf(rb"{\rtf1 {unclosed text") == "unclosed text"


def test_rtf_newline_collapse_and_strip():
    # 3+ consecutive newlines collapse to two, leading/trailing space is stripped
    rtf = rb"{\rtf1   \par\par\par\par   x   \par\par\par   }"
    assert extract_rtf(rtf) == "x"
    # exactly two newlines are kept
    assert extract_rtf(rb"{\rtf1 a\par\par b}") == "a\n\n b"


def test_rtf_not_rtf_raises():
    for bad in (b"", b"   ", b"not rtf", b"<html>{\\rtf", b"\xef\xbb\xbf{\\rtf1 x}"):
        with pytest.raises(ExtractorError, match="not an RTF document"):
            extract_rtf(bad)


def test_extract_dispatch_rtf():
    assert extract(rb"{\rtf1 dispatched RTF}", "doc.RTF") == "dispatched RTF"
