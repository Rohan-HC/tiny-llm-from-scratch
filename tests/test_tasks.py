from collections import Counter

import pytest

from tiny_llm.tasks import QUESTION, build_name_task, extract_name
from tiny_llm.tokenizer import BPETokenizer

EOT = "<|endoftext|>"


@pytest.fixture
def tokenizer():
    return BPETokenizer()


def _doc(name: str, index: int = 0) -> str:
    return f"Story {index}: a little child named {name} was very happy."


def test_extract_name_finds_first_match():
    assert extract_name("Once upon a time, a girl named Lily went home.") == "Lily"
    assert extract_name("A boy named Tom met a girl named Lily.") == "Tom"
    assert extract_name("No name here at all.") is None
    assert extract_name("named lily is lowercase") is None
    assert extract_name("named  Lily has two spaces") is None
    assert extract_name("unnamed Lily is not a match") is None


@pytest.mark.parametrize(
    ("doc", "expected_context"),
    [
        (
            "Once upon a time, a girl named Lily went to the park. She played all day.",
            "Once upon a time, a girl named Lily went to the park.",
        ),
        (
            "A boy named Max ran fast! He was happy.",
            "A boy named Max ran fast!",
        ),
        (
            "Who is named Ana? She is here.",
            "Who is named Ana?",
        ),
        (
            'The teacher said, "Hello, named Lily." Then she smiled.',
            'The teacher said, "Hello, named Lily."',
        ),
        (
            "A girl named Lily",
            "A girl named Lily",
        ),
        (
            "Hi. A girl named Lily ran. Bye.",
            "Hi. A girl named Lily ran.",
        ),
    ],
)
def test_context_ends_at_sentence_with_name(tokenizer, doc, expected_context):
    task = build_name_task(doc, "", tokenizer, block_size=512, max_context_tokens=100)
    assert len(task["train"]) == 1
    example = task["train"][0]
    assert example["prompt"] == f"{expected_context}\nQuestion: {QUESTION}\nAnswer:"


def test_prompt_target_and_labels(tokenizer):
    doc = "Once upon a time, a girl named Lily went to the park. She played."
    task = build_name_task(doc, "", tokenizer, block_size=512, max_context_tokens=100)
    assert task["question"] == QUESTION
    assert len(task["train"]) == 1
    example = task["train"][0]

    expected_context = "Once upon a time, a girl named Lily went to the park."
    expected_prompt = f"{expected_context}\nQuestion: {QUESTION}\nAnswer:"
    expected_target = " Lily<|endoftext|>"

    assert example["answer"] == "Lily"
    assert example["prompt"] == expected_prompt
    assert example["prompt_ids"] == tokenizer.encode(expected_prompt)
    assert example["target_ids"] == tokenizer.encode(expected_target)
    assert example["input_ids"] == example["prompt_ids"] + example["target_ids"]
    assert (
        example["labels"]
        == [-100] * len(example["prompt_ids"]) + example["target_ids"]
    )
    assert len(example["labels"]) == len(example["input_ids"])
    assert all(
        label == -100 for label in example["labels"][: len(example["prompt_ids"])]
    )
    assert example["labels"][len(example["prompt_ids"]) :] == example["target_ids"]


def test_target_roundtrip_includes_eot(tokenizer):
    task = build_name_task(
        "A girl named Lily went home.",
        "",
        tokenizer,
        block_size=512,
        max_context_tokens=100,
    )
    example = task["train"][0]
    eot_id = tokenizer.special_to_id["<|endoftext|>"]
    assert example["target_ids"][-1] == eot_id
    assert eot_id not in example["prompt_ids"]
    assert tokenizer.decode(example["target_ids"]) == " Lily<|endoftext|>"
    assert (
        tokenizer.decode(example["input_ids"])
        == example["prompt"] + " Lily<|endoftext|>"
    )


def test_all_examples_respect_block_size(tokenizer):
    text = EOT.join(
        _doc(name, i) for name in ("Lily", "Tom", "Ana") for i in range(4)
    )
    task = build_name_task(
        text,
        text,
        tokenizer,
        block_size=128,
        max_context_tokens=20,
        max_train=100,
        max_eval=100,
        max_per_name_train=10,
        max_per_name_eval=10,
    )
    assert task["train"] and task["eval"]
    for example in task["train"] + task["eval"]:
        assert len(example["input_ids"]) <= 128
        assert len(example["labels"]) == len(example["input_ids"])


def test_block_size_boundary(tokenizer):
    doc = "A girl named Lily."
    prompt = f"{doc}\nQuestion: {QUESTION}\nAnswer:"
    target = " Lily<|endoftext|>"
    n = len(tokenizer.encode(prompt)) + len(tokenizer.encode(target))

    kept = build_name_task(doc, "", tokenizer, block_size=n, max_context_tokens=100)
    assert len(kept["train"]) == 1

    dropped = build_name_task(
        doc, "", tokenizer, block_size=n - 1, max_context_tokens=100
    )
    assert dropped["train"] == []


def test_context_truncated_to_max_context_tokens(tokenizer):
    doc = (
        "Once upon a time there was a little girl named Lily who lived in a big "
        "house. She was happy."
    )
    task = build_name_task(
        doc, "", tokenizer, block_size=512, max_context_tokens=30
    )
    example = task["train"][0]
    context_part = example["prompt"].split("\nQuestion: ")[0]
    full_context = (
        "Once upon a time there was a little girl named Lily who lived in a big house."
    )
    expected = tokenizer.decode(tokenizer.encode(full_context)[-30:]).strip()
    assert context_part == expected
    assert len(tokenizer.encode(context_part)) <= 30
    assert "Lily" in context_part


def test_deduplicates_prompt_answer_pairs(tokenizer):
    doc = "A girl named Lily went home."
    text = EOT.join([doc, doc, f"  {doc}  "])
    task = build_name_task(
        text, "", tokenizer, block_size=512, max_context_tokens=100, max_train=100
    )
    assert len(task["train"]) == 1


def test_balancing_caps_per_name(tokenizer):
    docs = []
    for name, count in (("Lily", 5), ("Tom", 4), ("Ana", 3)):
        for i in range(count):
            docs.append(_doc(name, i))
    text = EOT.join(docs)
    task = build_name_task(
        text,
        text,
        tokenizer,
        block_size=512,
        max_context_tokens=100,
        max_per_name_train=2,
        max_per_name_eval=1,
        max_train=100,
        max_eval=100,
    )
    train_counts = Counter(example["answer"] for example in task["train"])
    eval_counts = Counter(example["answer"] for example in task["eval"])
    assert train_counts == {"Lily": 2, "Tom": 2, "Ana": 2}
    assert eval_counts == {"Lily": 1, "Tom": 1, "Ana": 1}
    assert task["stats"]["n_train"] == 6
    assert task["stats"]["n_eval"] == 3
    assert task["stats"]["unique_train_names"] == 3
    assert task["stats"]["unique_eval_names"] == 3


def test_balancing_caps_total(tokenizer):
    docs = [_doc(name, i) for name in ("Lily", "Tom", "Ana") for i in range(4)]
    text = EOT.join(docs)
    task = build_name_task(
        text,
        text,
        tokenizer,
        block_size=512,
        max_context_tokens=100,
        max_per_name_train=10,
        max_per_name_eval=10,
        max_train=5,
        max_eval=2,
    )
    assert len(task["train"]) == 5
    assert len(task["eval"]) == 2
    assert task["stats"]["n_train"] == 5
    assert task["stats"]["n_eval"] == 2


def test_deterministic_across_calls(tokenizer):
    docs = [
        _doc(name, i) for name in ("Lily", "Tom", "Ana", "Max") for i in range(4)
    ]
    text = EOT.join(docs)
    kwargs = dict(
        block_size=512,
        max_context_tokens=100,
        max_per_name_train=2,
        max_per_name_eval=1,
        max_train=5,
        max_eval=2,
        seed=123,
    )
    first = build_name_task(text, text, tokenizer, **kwargs)
    second = build_name_task(text, text, tokenizer, **kwargs)
    assert first == second


def test_majority_baseline_hand_built(tokenizer):
    train_docs = [
        "A girl named Lily went home.",
        "Another girl named Lily played.",
        "A third girl named Lily sang.",
        "A boy named Tom ran.",
    ]
    eval_docs = [
        "A girl named Lily smiled.",
        "Another girl named Lily laughed.",
        "A boy named Tom jumped.",
        "Another boy named Tom slept.",
    ]
    task = build_name_task(
        EOT.join(train_docs),
        EOT.join(eval_docs),
        tokenizer,
        block_size=512,
        max_context_tokens=100,
        max_per_name_train=10,
        max_per_name_eval=10,
        max_train=100,
        max_eval=100,
    )
    stats = task["stats"]
    assert stats["n_train"] == 4
    assert stats["n_eval"] == 4
    assert stats["unique_train_names"] == 2
    assert stats["unique_eval_names"] == 2
    assert stats["majority_name"] == "Lily"
    assert stats["majority_baseline_accuracy"] == pytest.approx(0.5)


def test_majority_baseline_zero_when_majority_absent_from_eval(tokenizer):
    task = build_name_task(
        "A girl named Lily went home.",
        "A boy named Tom ran.",
        tokenizer,
        block_size=512,
        max_context_tokens=100,
    )
    assert task["stats"]["majority_name"] == "Lily"
    assert task["stats"]["majority_baseline_accuracy"] == 0.0


def test_stats_averages(tokenizer):
    train = EOT.join(["A girl named Lily went home.", "A boy named Tom ran."])
    val = "A girl named Ana sang."
    task = build_name_task(
        train,
        val,
        tokenizer,
        block_size=512,
        max_context_tokens=100,
        max_per_name_train=10,
        max_per_name_eval=10,
        max_train=100,
        max_eval=100,
    )
    all_examples = task["train"] + task["eval"]
    expected_prompt = sum(
        len(example["prompt_ids"]) for example in all_examples
    ) / len(all_examples)
    expected_target = sum(
        len(example["target_ids"]) for example in all_examples
    ) / len(all_examples)
    assert task["stats"]["avg_prompt_tokens"] == pytest.approx(expected_prompt)
    assert task["stats"]["avg_target_tokens"] == pytest.approx(expected_target)


def test_docs_without_names_are_skipped(tokenizer):
    text = EOT.join(["Once upon a time there was a cat.", "A dog ran."])
    task = build_name_task(
        text, text, tokenizer, block_size=512, max_context_tokens=100
    )
    assert task["train"] == []
    assert task["eval"] == []
    stats = task["stats"]
    assert stats["n_train"] == 0
    assert stats["n_eval"] == 0
    assert stats["avg_prompt_tokens"] == 0.0
    assert stats["avg_target_tokens"] == 0.0
    assert stats["unique_train_names"] == 0
    assert stats["unique_eval_names"] == 0
    assert stats["majority_name"] == ""
    assert stats["majority_baseline_accuracy"] == 0.0


def test_splits_docs_on_eot_and_strips(tokenizer):
    text = f"  A girl named Lily went home.  {EOT}   {EOT}  A boy named Tom ran.  "
    task = build_name_task(
        text,
        "",
        tokenizer,
        block_size=512,
        max_context_tokens=100,
        max_per_name_train=10,
        max_train=100,
    )
    assert len(task["train"]) == 2
    assert {example["answer"] for example in task["train"]} == {"Lily", "Tom"}
    for example in task["train"]:
        assert not example["prompt"].startswith(" ")
        assert "  " not in example["prompt"]


def test_works_with_trained_bpe_tokenizer():
    text = (
        "Once upon a time, a girl named Lily went to the park. She was happy. "
        * 20
    )
    tokenizer = BPETokenizer.train(text, vocab_size=300)
    task = build_name_task(
        text, text, tokenizer, block_size=128, max_context_tokens=30
    )
    assert task["train"]
    example = task["train"][0]
    assert example["target_ids"][-1] == tokenizer.special_to_id["<|endoftext|>"]
    assert (
        tokenizer.decode(example["target_ids"])
        == f" {example['answer']}<|endoftext|>"
    )
    assert len(example["input_ids"]) <= 128
