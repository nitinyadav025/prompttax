from __future__ import annotations

import tiktoken

from prompttax.inspector import Tokenizer


def test_default_encoding_is_o200k() -> None:
    tokenizer = Tokenizer()

    assert tokenizer.name == "o200k"
    assert tokenizer.encoding_name == "o200k_base"
    assert tokenizer.notes == []


def test_cl100k_encoding_is_available() -> None:
    tokenizer = Tokenizer("cl100k")

    assert tokenizer.encoding_name == "cl100k_base"
    assert tokenizer.count("hello world") == len(
        tiktoken.get_encoding("cl100k_base").encode("hello world")
    )


def test_claude_encoding_maps_to_cl100k_base_without_raising() -> None:
    tokenizer = Tokenizer("claude")

    assert tokenizer.encoding_name == "cl100k_base"
    assert tokenizer.count("hello world") == len(
        tiktoken.get_encoding("cl100k_base").encode("hello world")
    )
    assert any("cl100k_base" in note for note in tokenizer.notes)


def test_unknown_encoding_raises_value_error() -> None:
    try:
        Tokenizer("gpt2")
    except ValueError as error:
        assert "gpt2" in str(error)
    else:
        raise AssertionError("expected ValueError for unknown encoding")


def test_counting_empty_text_is_zero() -> None:
    assert Tokenizer("o200k").count("") == 0
