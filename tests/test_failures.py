import pytest

from tiny_llm.failures import (
    GENERATION_FAILURE_CATEGORIES,
    NAME_FAILURE_CATEGORIES,
    build_failure_taxonomy,
    classify_generation_failure,
    classify_name_failure,
)

PROMPT = "The little girl named Lily went to the park."
GOOD = "Lily played on the swings and laughed with her friends."


def test_category_constants():
    assert NAME_FAILURE_CATEGORIES == (
        "empty_output",
        "repetition",
        "partial_match",
        "wrong_name",
        "non_name_output",
        "truncated",
    )
    assert GENERATION_FAILURE_CATEGORIES == (
        "empty_output",
        "repetition",
        "truncated",
        "off_topic",
        "incoherent",
        "short_output",
        "low_judge_score",
    )


@pytest.mark.parametrize(
    ("answer", "prediction"),
    [
        ("Lily", "Lily"),
        ("Lily", "lily"),
        ("Lily", "  Lily  "),
        ("Lily", "LILY"),
        ("O'Neil", " o'neil "),
    ],
)
def test_name_correct_returns_none(answer, prediction):
    assert classify_name_failure("prompt", answer, prediction) is None


@pytest.mark.parametrize("prediction", ["", "   ", "\n\t"])
def test_name_empty_output(prediction):
    assert classify_name_failure("prompt", "Lily", prediction) == "empty_output"


@pytest.mark.parametrize(
    "prediction",
    [
        "Lily Lily Lily",
        "lily lily lily",
        "Lily, Lily, Lily",
        "Lily Tom Lily Tom",
        "lily tom lily tom",
    ],
)
def test_name_repetition(prediction):
    assert (
        classify_name_failure("prompt", "Lily", prediction) == "repetition"
    )


def test_name_two_repeats_are_not_repetition():
    assert (
        classify_name_failure("prompt", "Lily", "Lily Lily")
        == "partial_match"
    )
    assert (
        classify_name_failure("prompt", "Lily", "Lily Tom Lily")
        == "partial_match"
    )


@pytest.mark.parametrize(
    ("answer", "prediction"),
    [
        ("Lily", "LilyAnn"),
        ("LilyAnn", "Lily"),
        ("Lily", "lilyann"),
        ("Lily", "Lily."),
        ("Lily", "Lily Tom"),
        ("Lily", "My Lily"),
    ],
)
def test_name_partial_match(answer, prediction):
    assert (
        classify_name_failure("prompt", answer, prediction)
        == "partial_match"
    )


def test_name_truncated():
    assert (
        classify_name_failure("prompt", "Lily", "Tom", hit_token_limit=True)
        == "truncated"
    )
    assert (
        classify_name_failure(
            "prompt", "Lily", "Tom Smith", hit_token_limit=True
        )
        == "truncated"
    )
    assert (
        classify_name_failure("prompt", "Lily", "Tom", hit_token_limit=False)
        == "wrong_name"
    )


@pytest.mark.parametrize(
    "prediction",
    [
        "Tom Smith",
        "123",
        "Tom2",
        "!!!",
        "...",
        "Tom_Smith",
        "Tom@Smith",
        "Tom\nSmith",
    ],
)
def test_name_non_name_output(prediction):
    assert (
        classify_name_failure("prompt", "Lily", prediction)
        == "non_name_output"
    )


@pytest.mark.parametrize(
    "prediction",
    ["Tom", "tom", "O'Neil", "Mary-Jane", "'Tom'", "Tom.", "Tom!"],
)
def test_name_wrong_name(prediction):
    assert classify_name_failure("prompt", "Lily", prediction) == "wrong_name"


def test_name_precedence_empty_before_partial():
    assert classify_name_failure("prompt", "Lily", "") == "empty_output"


def test_name_precedence_repetition_before_partial():
    assert (
        classify_name_failure("prompt", "Lily", "Lily Lily Lily")
        == "repetition"
    )


def test_name_precedence_partial_before_truncated():
    assert (
        classify_name_failure(
            "prompt", "Lily", "LilyAnn", hit_token_limit=True
        )
        == "partial_match"
    )


def test_name_precedence_truncated_before_non_name():
    assert (
        classify_name_failure(
            "prompt", "Lily", "Tom Smith", hit_token_limit=True
        )
        == "truncated"
    )


def test_name_precedence_repetition_before_truncated():
    assert (
        classify_name_failure(
            "prompt", "Lily", "Tom Tom Tom", hit_token_limit=True
        )
        == "repetition"
    )


def test_name_max_new_tokens_is_accepted():
    assert (
        classify_name_failure("prompt", "Lily", "Tom", max_new_tokens=1)
        == "wrong_name"
    )


def test_generation_good_continuation_returns_empty():
    assert classify_generation_failure(PROMPT, GOOD) == []


@pytest.mark.parametrize("continuation", ["", "   ", "\n\t"])
def test_generation_empty_output(continuation):
    assert classify_generation_failure(PROMPT, continuation) == [
        "empty_output"
    ]


def test_generation_empty_output_with_low_judge():
    assert classify_generation_failure(PROMPT, "", judge_score=1.0) == [
        "empty_output",
        "low_judge_score",
    ]


def test_generation_short_output():
    assert classify_generation_failure(PROMPT, "Lily ran.") == ["short_output"]


def test_generation_min_words_threshold():
    continuation = "Lily ran home."
    assert classify_generation_failure(PROMPT, continuation, min_words=3) == []
    assert classify_generation_failure(
        PROMPT, continuation, min_words=4
    ) == ["short_output"]


def test_generation_repetition_trigram():
    continuation = (
        "Lily ran to the park and Lily ran to the park and Lily ran to the "
        "park."
    )
    assert classify_generation_failure(PROMPT, continuation) == ["repetition"]


def test_generation_repetition_consecutive_word():
    continuation = (
        "Lily Lily Lily Lily ran to the park and played with her friends."
    )
    assert classify_generation_failure(PROMPT, continuation) == ["repetition"]


def test_generation_repetition_sentence():
    continuation = (
        "Lily ran to the park. Lily ran to the park. She played with her "
        "friends."
    )
    assert classify_generation_failure(PROMPT, continuation) == ["repetition"]


def test_generation_trigram_twice_is_not_repetition():
    continuation = (
        "Lily ran to the park and then Lily ran to the park with her friends."
    )
    assert classify_generation_failure(PROMPT, continuation) == []


def test_generation_three_consecutive_words_is_not_repetition():
    continuation = (
        "Lily Lily Lily ran to the park and played with her friends."
    )
    assert classify_generation_failure(PROMPT, continuation) == []


def test_generation_truncated():
    continuation = "Lily ran to the park and played with her friends"
    assert classify_generation_failure(PROMPT, continuation) == ["truncated"]


@pytest.mark.parametrize("ending", [".", "!", "?", '"', "'", "”", "’"])
def test_generation_sentence_endings_not_truncated(ending):
    continuation = f"Lily ran to the park and played with her friends{ending}"
    assert classify_generation_failure(PROMPT, continuation) == []


def test_generation_off_topic():
    continuation = "The robot built a spaceship and flew to the moon."
    assert classify_generation_failure(PROMPT, continuation) == ["off_topic"]


def test_generation_no_off_topic_when_prompt_has_no_content_words():
    continuation = "The robot built a spaceship and flew to the moon."
    assert classify_generation_failure("Hi there.", continuation) == []


def test_generation_incoherent_non_alphabetic_ratio():
    continuation = "Lily 1234 @@@ #### !!!! 5678 ran to the park and played."
    assert classify_generation_failure(PROMPT, continuation) == ["incoherent"]


def test_generation_incoherent_long_words():
    continuation = (
        "Lily supercalifragilisticexpialidocious "
        "antidisestablishmentarianism pneumonoultramicroscopic "
        "ran to the park."
    )
    assert classify_generation_failure(PROMPT, continuation) == ["incoherent"]


def test_generation_incoherent_long_without_sentence_punctuation():
    continuation = (
        "Lily ran to the park and played with her friends and they had fun "
        "and laughed and smiled and sang songs together"
    )
    assert classify_generation_failure(PROMPT, continuation) == [
        "truncated",
        "incoherent",
    ]


def test_generation_long_with_sentence_punctuation_is_fine():
    continuation = (
        "Lily ran to the park and played with her friends and they had fun "
        "and laughed and smiled and sang songs together."
    )
    assert classify_generation_failure(PROMPT, continuation) == []


def test_generation_low_judge_score_only():
    assert classify_generation_failure(PROMPT, GOOD, judge_score=1.0) == [
        "low_judge_score"
    ]


def test_generation_judge_threshold_boundary():
    assert classify_generation_failure(PROMPT, GOOD, judge_score=2.5) == []
    assert classify_generation_failure(PROMPT, GOOD, judge_score=2.49) == [
        "low_judge_score"
    ]
    assert classify_generation_failure(PROMPT, GOOD, judge_score=4.0) == []


def test_generation_low_judge_with_incoherent_heuristic():
    continuation = "Lily 1234 @@@ #### !!!! 5678 ran to the park and played."
    assert classify_generation_failure(
        PROMPT, continuation, judge_score=1.0
    ) == ["incoherent", "low_judge_score"]


def test_generation_high_judge_does_not_suppress_incoherent():
    continuation = "Lily 1234 @@@ #### !!!! 5678 ran to the park and played."
    assert classify_generation_failure(
        PROMPT, continuation, judge_score=4.0
    ) == ["incoherent"]


def test_generation_multiple_categories_in_canonical_order():
    assert classify_generation_failure(PROMPT, "Hello") == [
        "truncated",
        "off_topic",
        "short_output",
    ]


def test_generation_max_new_tokens_is_accepted():
    assert classify_generation_failure(PROMPT, GOOD, max_new_tokens=1) == []


def test_taxonomy_empty_inputs():
    result = build_failure_taxonomy([], [])
    for key in ("name_task", "generation", "combined"):
        section = result[key]
        assert section["total"] == 0
        assert section["failures"] == 0
        assert section["failure_rate"] == 0.0
        assert section["categories"] == []


def test_taxonomy_name_task_counts_and_rates():
    records = [
        {"prompt": "p1", "answer": "Lily", "prediction": "Lily", "correct": True},
        {"prompt": "p2", "answer": "Lily", "prediction": "Tom", "correct": False},
        {"prompt": "p3", "answer": "Lily", "prediction": "Tom", "correct": False},
        {"prompt": "p4", "answer": "Lily", "prediction": "", "correct": False},
        {
            "prompt": "p5",
            "answer": "Lily",
            "prediction": "Tom",
            "correct": False,
            "hit_token_limit": True,
        },
    ]
    result = build_failure_taxonomy(records, [])
    name_task = result["name_task"]
    assert name_task["total"] == 5
    assert name_task["failures"] == 4
    assert name_task["failure_rate"] == pytest.approx(4 / 5)
    names = [row["name"] for row in name_task["categories"]]
    assert names == ["wrong_name", "empty_output", "truncated"]
    categories = {row["name"]: row for row in name_task["categories"]}
    assert categories["wrong_name"]["count"] == 2
    assert categories["wrong_name"]["rate"] == pytest.approx(2 / 5)
    assert categories["empty_output"]["count"] == 1
    assert categories["empty_output"]["rate"] == pytest.approx(1 / 5)
    assert categories["truncated"]["count"] == 1
    assert categories["truncated"]["rate"] == pytest.approx(1 / 5)
    assert categories["wrong_name"]["examples"][0] == {
        "prompt": "p2",
        "answer": "Lily",
        "prediction": "Tom",
        "category": "wrong_name",
    }


def test_taxonomy_generation_counts_and_examples():
    records = [
        {"prompt": PROMPT, "continuation": GOOD},
        {
            "prompt": PROMPT,
            "continuation": "The robot built a spaceship and flew to the moon.",
            "judge": {"score": 4.0},
        },
        {
            "prompt": PROMPT,
            "continuation": "Hello",
            "judge": {"score": 1.5},
        },
    ]
    result = build_failure_taxonomy([], records)
    generation = result["generation"]
    assert generation["total"] == 3
    assert generation["failures"] == 2
    assert generation["failure_rate"] == pytest.approx(2 / 3)
    names = [row["name"] for row in generation["categories"]]
    assert names == [
        "off_topic",
        "low_judge_score",
        "short_output",
        "truncated",
    ]
    categories = {row["name"]: row for row in generation["categories"]}
    assert categories["off_topic"]["count"] == 2
    assert categories["off_topic"]["rate"] == pytest.approx(2 / 3)
    assert categories["truncated"]["count"] == 1
    assert categories["short_output"]["count"] == 1
    assert categories["low_judge_score"]["count"] == 1
    assert "incoherent" not in categories
    off_topic_example = categories["off_topic"]["examples"][0]
    assert off_topic_example == {
        "prompt": PROMPT,
        "continuation": "The robot built a spaceship and flew to the moon.",
        "categories": ["off_topic"],
        "judge_score": 4.0,
    }
    hello_example = categories["low_judge_score"]["examples"][0]
    assert hello_example["categories"] == [
        "truncated",
        "off_topic",
        "short_output",
        "low_judge_score",
    ]
    assert hello_example["judge_score"] == 1.5


def test_taxonomy_generation_missing_judge():
    records = [
        {
            "prompt": PROMPT,
            "continuation": "The robot built a spaceship and flew to the moon.",
        },
        {
            "prompt": PROMPT,
            "continuation": "Hello",
            "judge": {},
        },
    ]
    result = build_failure_taxonomy([], records)
    examples = result["generation"]["categories"][0]["examples"]
    assert all(example["judge_score"] is None for example in examples)


def test_taxonomy_judge_score_is_float():
    records = [
        {"prompt": PROMPT, "continuation": GOOD, "judge": {"score": 1}},
    ]
    result = build_failure_taxonomy([], records)
    example = result["generation"]["categories"][0]["examples"][0]
    assert example["judge_score"] == 1.0
    assert isinstance(example["judge_score"], float)


def test_taxonomy_example_limit():
    records = [
        {
            "prompt": f"p{i}",
            "answer": "Lily",
            "prediction": "Tom",
            "correct": False,
        }
        for i in range(5)
    ]
    limited = build_failure_taxonomy(records, [], max_examples=2)
    examples = limited["name_task"]["categories"][0]["examples"]
    assert [example["prompt"] for example in examples] == ["p0", "p1"]

    default = build_failure_taxonomy(records, [])
    assert len(default["name_task"]["categories"][0]["examples"]) == 3

    zero = build_failure_taxonomy(records, [], max_examples=0)
    assert zero["name_task"]["categories"][0]["examples"] == []


def test_taxonomy_negative_max_examples_raises():
    with pytest.raises(ValueError):
        build_failure_taxonomy([], [], max_examples=-1)


def test_taxonomy_sorting_by_count_then_name():
    records = [
        {"prompt": "a", "answer": "Lily", "prediction": "Tom", "correct": False},
        {"prompt": "b", "answer": "Lily", "prediction": "Tom", "correct": False},
        {"prompt": "c", "answer": "Lily", "prediction": "", "correct": False},
        {
            "prompt": "d",
            "answer": "Lily",
            "prediction": "Tom Smith",
            "correct": False,
        },
    ]
    result = build_failure_taxonomy(records, [])
    names = [row["name"] for row in result["name_task"]["categories"]]
    assert names == ["wrong_name", "empty_output", "non_name_output"]


def test_taxonomy_combined_totals_and_merges_categories():
    name_records = [
        {"prompt": "p1", "answer": "Lily", "prediction": "", "correct": False},
        {"prompt": "p2", "answer": "Lily", "prediction": "Tom", "correct": False},
        {"prompt": "p3", "answer": "Lily", "prediction": "Lily", "correct": True},
    ]
    generation_records = [
        {"prompt": PROMPT, "continuation": ""},
        {"prompt": PROMPT, "continuation": "Hello"},
        {"prompt": PROMPT, "continuation": GOOD},
    ]
    result = build_failure_taxonomy(name_records, generation_records)
    combined = result["combined"]
    assert combined["total"] == 6
    assert combined["failures"] == 4
    assert combined["failure_rate"] == pytest.approx(4 / 6)
    names = [row["name"] for row in combined["categories"]]
    assert names == [
        "empty_output",
        "off_topic",
        "short_output",
        "truncated",
        "wrong_name",
    ]
    categories = {row["name"]: row for row in combined["categories"]}
    assert categories["empty_output"]["count"] == 2
    assert categories["empty_output"]["rate"] == pytest.approx(2 / 6)
    assert categories["wrong_name"]["count"] == 1
    assert categories["off_topic"]["count"] == 1
    assert categories["truncated"]["count"] == 1
    assert categories["short_output"]["count"] == 1
    empty_examples = categories["empty_output"]["examples"]
    assert len(empty_examples) == 2
    assert empty_examples[0] == {
        "prompt": "p1",
        "answer": "Lily",
        "prediction": "",
        "category": "empty_output",
        "task": "name_task",
    }
    assert empty_examples[1] == {
        "prompt": PROMPT,
        "continuation": "",
        "categories": ["empty_output"],
        "judge_score": None,
        "task": "generation",
    }


def test_taxonomy_combined_with_only_generation():
    result = build_failure_taxonomy([], [{"prompt": PROMPT, "continuation": ""}])
    assert result["name_task"]["total"] == 0
    assert result["name_task"]["categories"] == []
    assert result["combined"]["total"] == 1
    assert result["combined"]["failures"] == 1
    assert result["combined"]["failure_rate"] == 1.0
    assert result["combined"]["categories"][0]["name"] == "empty_output"
    assert result["combined"]["categories"][0]["rate"] == 1.0


def test_taxonomy_inconsistent_name_record_counts_failure_without_category():
    records = [
        {
            "prompt": "p",
            "answer": "Lily",
            "prediction": "Lily",
            "correct": False,
        },
    ]
    result = build_failure_taxonomy(records, [])
    assert result["name_task"]["total"] == 1
    assert result["name_task"]["failures"] == 1
    assert result["name_task"]["failure_rate"] == 1.0
    assert result["name_task"]["categories"] == []


def test_taxonomy_missing_correct_uses_classification():
    records = [
        {"prompt": "p1", "answer": "Lily", "prediction": "Lily"},
        {"prompt": "p2", "answer": "Lily", "prediction": "Tom"},
    ]
    result = build_failure_taxonomy(records, [])
    assert result["name_task"]["failures"] == 1
    assert result["name_task"]["categories"][0]["name"] == "wrong_name"
