from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

import tiny_llm.post_training as post_training
from tiny_llm.config import ModelConfig
from tiny_llm.finetune import batched_greedy_generate
from tiny_llm.model import GPT
from tiny_llm.post_training import (
    _ExampleSampler,
    _sample_from_logits,
    _sample_reward,
    batched_completion_logprobs,
    batched_sample_generate,
    batched_sequence_logprob,
    build_parser,
    build_preference_pairs,
    compute_group_advantages,
    dpo_loss,
    dpo_metrics,
    grpo_loss,
    main,
    run_dpo,
    run_full_finetune,
    run_grpo,
    run_lora_baseline,
    run_post_training,
    sequence_logprob,
)
from tiny_llm.tasks import build_name_task
from tiny_llm.tokenizer import BPETokenizer

NAMES = ["Lily", "Tim", "Sam", "Mia", "Leo", "Ava", "Max", "Zoe", "Ben", "Ella"]
VERBS_TO = [
    "ran",
    "walked",
    "went",
    "skipped",
    "hopped",
    "flew",
    "crawled",
    "marched",
    "dashed",
    "strolled",
]
VERBS_IN = [
    "played",
    "sat",
    "stood",
    "smiled",
    "laughed",
    "slept",
    "read",
    "sang",
    "ate",
    "hid",
]
PLACES = [
    "park",
    "yard",
    "hill",
    "beach",
    "garden",
    "river",
    "road",
    "field",
    "woods",
    "lake",
]


def _story(i: int) -> str:
    name = NAMES[i % len(NAMES)]
    verb_idx = (i // len(NAMES)) % 10
    place = PLACES[(i // (len(NAMES) * 10)) % len(PLACES)]
    if verb_idx < len(VERBS_TO):
        return f"A child named {name} {VERBS_TO[verb_idx]} to the {place}."
    return (
        f"A child named {name} {VERBS_IN[verb_idx - len(VERBS_TO)]} "
        f"in the {place}."
    )


def _write_corpus(cleaned_dir: Path) -> tuple[str, str]:
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    train_text = "<|endoftext|>".join(_story(i) for i in range(50))
    val_text = "<|endoftext|>".join(_story(i) for i in range(50, 62))
    (cleaned_dir / "train.txt").write_text(train_text, encoding="utf-8")
    (cleaned_dir / "val.txt").write_text(val_text, encoding="utf-8")
    return train_text, val_text


def _build_tiny_assets(tmp_path: Path):
    cleaned_dir = tmp_path / "cleaned"
    train_text, val_text = _write_corpus(cleaned_dir)
    tokenizer = BPETokenizer.train(
        train_text + "<|endoftext|>" + val_text, vocab_size=320
    )
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=64,
        n_layer=1,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        tie_weights=True,
    )
    torch.manual_seed(0)
    model = GPT(cfg)
    checkpoint_path = tmp_path / "base.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "model_config": asdict(cfg),
            "step": 0,
            "val_loss": 0.0,
            "train_config": {},
        },
        checkpoint_path,
    )
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    train_ids = np.asarray(tokenizer.encode(train_text), dtype=np.uint16)
    val_ids = np.asarray(tokenizer.encode(val_text), dtype=np.uint16)
    train_ids.tofile(data_dir / "train.bin")
    val_ids.tofile(data_dir / "val.bin")
    return cleaned_dir, tokenizer_path, checkpoint_path, data_dir, tokenizer, train_text, val_text


@pytest.fixture
def cfg():
    return ModelConfig(
        vocab_size=64,
        block_size=32,
        n_layer=1,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )


@pytest.fixture
def model(cfg):
    torch.manual_seed(0)
    m = GPT(cfg)
    m.eval()
    return m


def test_example_sampler_deterministic_and_cycles():
    examples = list(range(10))
    a = _ExampleSampler(examples, batch_size=5, seed=7)
    b = _ExampleSampler(examples, batch_size=5, seed=7)
    batches_a = [a.next_batch() for _ in range(4)]
    batches_b = [b.next_batch() for _ in range(4)]
    assert batches_a == batches_b
    assert all(len(batch) == 5 for batch in batches_a)
    assert sorted(batches_a[0] + batches_a[1]) == list(range(10))
    assert sorted(batches_a[2] + batches_a[3]) == list(range(10))
    with pytest.raises(ValueError):
        _ExampleSampler([], batch_size=2, seed=0)
    with pytest.raises(ValueError):
        _ExampleSampler([1, 2], batch_size=0, seed=0)


def test_build_preference_pairs():
    tokenizer = BPETokenizer()
    examples = []
    for i, name in enumerate(["Lily", "Tim", "Sam"]):
        target = f" {name}<|endoftext|>"
        target_ids = tokenizer.encode(target)
        prompt_ids = [1, 2, i]
        examples.append(
            {
                "prompt": f"prompt {i}",
                "answer": name,
                "prompt_ids": prompt_ids,
                "target_ids": target_ids,
                "input_ids": prompt_ids + target_ids,
                "labels": [-100] * len(prompt_ids) + target_ids,
            }
        )
    pairs = build_preference_pairs(examples, tokenizer, seed=11, block_size=128)
    assert len(pairs) == 3
    for pair, example in zip(pairs, examples):
        assert pair["answer"] == example["answer"]
        assert pair["rejected_answer"] != pair["answer"]
        assert pair["chosen_ids"] == example["input_ids"]
        assert pair["rejected_ids"] == example["prompt_ids"] + pair["rejected_target_ids"]
        assert pair["rejected_ids"] != pair["chosen_ids"]
        assert pair["chosen_target_ids"] == example["target_ids"]
    again = build_preference_pairs(examples, tokenizer, seed=11, block_size=128)
    assert [p["rejected_answer"] for p in pairs] == [
        p["rejected_answer"] for p in again
    ]
    limited = build_preference_pairs(
        examples, tokenizer, seed=11, max_pairs=2, block_size=128
    )
    assert len(limited) == 2
    assert build_preference_pairs(examples[:1], tokenizer) == []
    filtered = build_preference_pairs(
        examples, tokenizer, seed=11, block_size=2
    )
    assert filtered == []


def test_batched_sequence_logprob_matches_manual(model):
    prompts = [[1, 2, 3], [4, 5, 6, 7]]
    targets = [[8, 9], [10, 11, 12]]
    logprobs = batched_sequence_logprob(model, prompts, targets, device="cpu")
    assert logprobs.shape == (2,)
    manual = []
    for prompt, target in zip(prompts, targets):
        ids = prompt + target
        logits, _ = model(torch.tensor([ids]))
        log_probs = torch.log_softmax(
            logits[0, len(prompt) - 1 : len(prompt) - 1 + len(target)], dim=-1
        )
        manual.append(
            log_probs.gather(1, torch.tensor(target)[:, None]).sum().item()
        )
    assert torch.allclose(logprobs, torch.tensor(manual), atol=1e-5)
    single = sequence_logprob(model, prompts[0], targets[0], device="cpu")
    assert torch.allclose(single, logprobs[0], atol=1e-6)

    logprobs.sum().backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()
    )

    empty = batched_sequence_logprob(model, [], [], device="cpu")
    assert empty.numel() == 0
    with pytest.raises(ValueError):
        batched_sequence_logprob(model, [[1]], [], device="cpu")
    with pytest.raises(ValueError):
        batched_sequence_logprob(model, [[]], [[1]], device="cpu")
    with pytest.raises(ValueError):
        batched_sequence_logprob(model, [[1]], [[]], device="cpu")


def test_dpo_loss_and_metrics():
    chosen = torch.tensor([1.0, 2.0], requires_grad=True)
    rejected = torch.tensor([0.5, 1.0])
    loss = dpo_loss(chosen, rejected, chosen.detach(), rejected, beta=0.1)
    assert loss.item() == pytest.approx(math.log(2.0), abs=1e-6)
    loss.backward()
    assert chosen.grad is not None and chosen.grad.abs().sum() > 0

    better = dpo_loss(
        chosen.detach() + 1.0,
        rejected,
        chosen.detach(),
        rejected,
        beta=0.1,
    )
    assert better.item() < math.log(2.0)
    with pytest.raises(ValueError):
        dpo_loss(chosen.detach(), rejected, chosen.detach(), rejected, beta=0.0)

    metrics = dpo_metrics(
        torch.tensor([2.0, 2.0]),
        torch.tensor([0.0, 0.0]),
        torch.tensor([1.0, 1.0]),
        torch.tensor([0.5, 0.5]),
        beta=0.1,
    )
    assert set(metrics) == {
        "loss",
        "preference_accuracy",
        "mean_margin",
        "implicit_reward_accuracy",
        "mean_logit",
    }
    assert metrics["preference_accuracy"] == 1.0
    assert metrics["mean_margin"] == pytest.approx(2.0)
    assert metrics["implicit_reward_accuracy"] == 1.0
    assert metrics["mean_logit"] == pytest.approx(1.5)
    assert math.isfinite(metrics["loss"])


def test_compute_group_advantages():
    advantages = compute_group_advantages([1.0, 0.0, 0.0, 1.0], group_size=2)
    assert advantages == pytest.approx([1.0, -1.0, -1.0, 1.0], abs=1e-5)
    equal = compute_group_advantages([1.0, 1.0, 0.0, 0.0], group_size=2)
    assert equal == [0.0, 0.0, 0.0, 0.0]
    mixed = compute_group_advantages([1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0], group_size=4)
    assert mixed[:4] == pytest.approx([1.0, -1.0, -1.0, 1.0], abs=1e-5)
    assert mixed[4:] == [0.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        compute_group_advantages([1.0, 0.0], group_size=0)
    with pytest.raises(ValueError):
        compute_group_advantages([1.0, 0.0, 1.0], group_size=2)


def test_grpo_loss_objective_clipping_and_kl():
    new = [torch.tensor([-1.0, -2.0], requires_grad=True)]
    old = [torch.tensor([-1.0, -2.0])]
    ref = [torch.tensor([-1.0, -2.0])]
    loss, stats = grpo_loss(new, old, ref, [1.0], clip_eps=0.2, kl_beta=0.0)
    assert loss.item() == pytest.approx(-1.0)
    assert stats["mean_ratio"] == pytest.approx(1.0)
    assert stats["mean_kl"] == pytest.approx(0.0)
    assert stats["mean_surrogate"] == pytest.approx(1.0)
    assert stats["clipped_fraction"] == 0.0
    loss.backward()
    assert new[0].grad is not None and new[0].grad.abs().sum() > 0

    new_clipped = [torch.tensor([-0.5, -1.5], requires_grad=True)]
    loss_clipped, stats_clipped = grpo_loss(
        new_clipped, old, ref, [1.0], clip_eps=0.2, kl_beta=0.0
    )
    assert loss_clipped.item() == pytest.approx(-1.2, abs=1e-5)
    assert stats_clipped["mean_surrogate"] == pytest.approx(1.2, abs=1e-5)
    assert stats_clipped["clipped_fraction"] == 1.0
    assert stats_clipped["mean_kl"] > 0.0

    loss_kl, stats_kl = grpo_loss(
        [torch.tensor([-1.0, -2.0], requires_grad=True)],
        old,
        ref,
        [0.0],
        clip_eps=0.2,
        kl_beta=0.1,
    )
    assert loss_kl.item() == pytest.approx(0.0)
    assert stats_kl["mean_kl"] == pytest.approx(0.0)

    loss_neg, stats_neg = grpo_loss(
        [torch.tensor([-2.0, -3.0], requires_grad=True)],
        old,
        ref,
        [-1.0],
        clip_eps=0.2,
        kl_beta=0.0,
    )
    assert loss_neg.item() == pytest.approx(0.8, abs=1e-5)
    assert stats_neg["mean_surrogate"] == pytest.approx(-0.8, abs=1e-5)
    assert stats_neg["clipped_fraction"] == 1.0

    empty_loss, empty_stats = grpo_loss(
        [torch.zeros(0)], [torch.zeros(0)], [torch.zeros(0)], [1.0]
    )
    assert empty_loss.item() == 0.0
    assert empty_stats["tokens"] == 0
    with pytest.raises(ValueError):
        grpo_loss(new, old, ref, [1.0], clip_eps=0.0)
    with pytest.raises(ValueError):
        grpo_loss(new, old, ref, [1.0], kl_beta=-0.1)
    with pytest.raises(ValueError):
        grpo_loss(new, old, ref, [])


def test_sample_from_logits():
    logits = torch.tensor([[1.0, 5.0, 2.0], [3.0, 0.0, 1.0]])
    greedy = _sample_from_logits(logits, 0.0, None, None, None)
    assert greedy.tolist() == [1, 0]
    top1 = _sample_from_logits(logits, 1.0, 1, None, torch.Generator().manual_seed(0))
    assert top1.tolist() == [1, 0]
    top_p = _sample_from_logits(
        logits, 1.0, None, 0.5, torch.Generator().manual_seed(0)
    )
    assert top_p.tolist() == [1, 0]
    a = _sample_from_logits(logits, 1.0, None, None, torch.Generator().manual_seed(3))
    b = _sample_from_logits(logits, 1.0, None, None, torch.Generator().manual_seed(3))
    assert torch.equal(a, b)


def test_batched_sample_generate(model):
    prompts = [[1, 2, 3], [4, 5, 6, 7]]
    g1 = torch.Generator().manual_seed(5)
    g2 = torch.Generator().manual_seed(5)
    a = batched_sample_generate(
        model,
        prompts,
        max_new_tokens=4,
        temperature=1.0,
        top_p=0.95,
        block_size=32,
        device="cpu",
        generator=g1,
    )
    b = batched_sample_generate(
        model,
        prompts,
        max_new_tokens=4,
        temperature=1.0,
        top_p=0.95,
        block_size=32,
        device="cpu",
        generator=g2,
    )
    assert a == b
    assert len(a) == 2 and all(len(seq) == 4 for seq in a)
    assert all(0 <= tok < 64 for seq in a for tok in seq)

    greedy = batched_sample_generate(
        model,
        prompts,
        max_new_tokens=4,
        temperature=0.0,
        block_size=32,
        device="cpu",
    )
    reference = batched_greedy_generate(
        model, prompts, max_new_tokens=4, block_size=32, device="cpu"
    )
    assert greedy == reference

    eos = batched_sample_generate(
        model,
        [[1, 2, 3]],
        max_new_tokens=4,
        temperature=0.0,
        eos_id=greedy[0][0],
        block_size=32,
        device="cpu",
    )
    assert eos == [[]]
    assert batched_sample_generate(model, [], max_new_tokens=4) == []
    assert batched_sample_generate(model, prompts, max_new_tokens=0) == [[], []]
    with pytest.raises(ValueError):
        batched_sample_generate(
            model, [[1] * 30], max_new_tokens=4, block_size=32, device="cpu"
        )


def test_batched_completion_logprobs(model):
    prompts = [[1, 2, 3], [4, 5, 6, 7], [8, 9]]
    completions = [[10, 11], [12, 13, 14], []]
    logprobs = batched_completion_logprobs(model, prompts, completions, device="cpu")
    assert [lp.numel() for lp in logprobs] == [2, 3, 0]
    expected = batched_sequence_logprob(
        model, prompts[:2], completions[:2], device="cpu"
    )
    assert torch.allclose(logprobs[0].sum(), expected[0], atol=1e-5)
    assert torch.allclose(logprobs[1].sum(), expected[1], atol=1e-5)
    logprobs[0].sum().backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()
    )
    with pytest.raises(ValueError):
        batched_completion_logprobs(model, [[1]], [], device="cpu")
    with pytest.raises(ValueError):
        batched_completion_logprobs(model, [[]], [[1]], device="cpu")


def test_sample_reward(model):
    tokenizer = BPETokenizer()
    examples = [
        {
            "prompt": "p1",
            "answer": "Lily",
            "prompt_ids": [1, 2, 3],
        },
        {
            "prompt": "p2",
            "answer": "Tim",
            "prompt_ids": [4, 5, 6],
        },
    ]
    result = _sample_reward(
        model,
        examples,
        tokenizer,
        block_size=32,
        device=torch.device("cpu"),
        group_size=2,
        max_new_tokens=4,
        temperature=1.0,
        top_k=None,
        top_p=0.95,
        eos_id=None,
        seed=7,
        ref_model=None,
    )
    assert result["n_prompts"] == 2
    assert result["group_size"] == 2
    assert 0.0 <= result["mean_reward"] <= 1.0
    assert result["mean_reward"] == pytest.approx(result["completion_accuracy"])
    assert result["mean_group_std"] >= 0.0
    assert result["mean_kl_to_ref"] == 0.0
    assert len(result["samples"]) == 2
    for sample in result["samples"]:
        assert len(sample["completions"]) == 2
        assert len(sample["rewards"]) == 2
        assert all(reward in (0.0, 1.0) for reward in sample["rewards"])
    again = _sample_reward(
        model,
        examples,
        tokenizer,
        block_size=32,
        device=torch.device("cpu"),
        group_size=2,
        max_new_tokens=4,
        temperature=1.0,
        top_k=None,
        top_p=0.95,
        eos_id=None,
        seed=7,
        ref_model=model,
    )
    assert again["mean_reward"] == pytest.approx(result["mean_reward"])
    assert again["mean_kl_to_ref"] >= 0.0


def test_run_full_finetune_end_to_end(tmp_path):
    (
        cleaned_dir,
        tokenizer_path,
        checkpoint_path,
        data_dir,
        _,
        _,
        _,
    ) = _build_tiny_assets(tmp_path)
    results = run_full_finetune(
        base_checkpoint=str(checkpoint_path),
        tokenizer_path=str(tokenizer_path),
        cleaned_dir=str(cleaned_dir),
        data_dir=str(data_dir),
        steps=4,
        batch_size=4,
        eval_interval=2,
        max_train=24,
        max_eval=12,
        max_new_tokens=4,
        val_batches=2,
        val_batch_size=2,
        lr=1e-2,
        device="cpu",
    )
    assert set(results) == {
        "config",
        "model",
        "before",
        "after",
        "forgetting",
        "best_step",
        "curve",
        "samples",
    }
    assert results["config"]["steps"] == 4
    assert results["config"]["device"] == "cpu"
    assert results["model"]["trainable_params"] == results["model"]["total_params"]
    for section in ("before", "after"):
        assert 0.0 <= results[section]["name_accuracy"] <= 1.0
        assert math.isfinite(results[section]["name_target_loss"])
        assert math.isfinite(results[section]["val_loss"])
        assert results[section]["val_perplexity"] == pytest.approx(
            math.exp(results[section]["val_loss"])
        )
    assert results["forgetting"]["val_loss_delta"] == pytest.approx(
        results["after"]["val_loss"] - results["before"]["val_loss"]
    )
    assert results["forgetting"]["name_accuracy_gain"] == pytest.approx(
        results["after"]["name_accuracy"] - results["before"]["name_accuracy"]
    )
    assert results["best_step"] in (2, 4)
    assert [point["step"] for point in results["curve"]] == [0, 2, 4]
    assert results["curve"][0]["train_loss"] is None
    for point in results["curve"]:
        assert point["val_loss"] is not None
        assert math.isfinite(point["val_loss"])
    assert 0 < len(results["samples"]) <= 8


def test_run_lora_baseline_end_to_end(tmp_path):
    (
        cleaned_dir,
        tokenizer_path,
        checkpoint_path,
        data_dir,
        _,
        _,
        _,
    ) = _build_tiny_assets(tmp_path)
    results = run_lora_baseline(
        base_checkpoint=str(checkpoint_path),
        tokenizer_path=str(tokenizer_path),
        cleaned_dir=str(cleaned_dir),
        data_dir=str(data_dir),
        steps=4,
        batch_size=4,
        eval_interval=2,
        max_train=24,
        max_eval=12,
        max_new_tokens=4,
        val_batches=2,
        val_batch_size=2,
        lr=1e-2,
        device="cpu",
    )
    assert set(results) == {
        "config",
        "model",
        "before",
        "after",
        "forgetting",
        "best_step",
        "curve",
        "samples",
    }
    assert results["config"]["lora_r"] == 8
    assert results["model"]["trainable_params"] < results["model"]["total_params"]
    assert 0.0 < results["model"]["trainable_fraction"] < 1.0
    assert results["forgetting"]["val_loss_delta"] == pytest.approx(
        results["after"]["val_loss"] - results["before"]["val_loss"]
    )
    assert results["best_step"] in (2, 4)
    assert [point["step"] for point in results["curve"]] == [0, 2, 4]
    for point in results["curve"]:
        assert point["val_loss"] is not None


def test_run_dpo_end_to_end(tmp_path):
    (
        cleaned_dir,
        tokenizer_path,
        checkpoint_path,
        _,
        _,
        _,
        _,
    ) = _build_tiny_assets(tmp_path)
    results = run_dpo(
        base_checkpoint=str(checkpoint_path),
        tokenizer_path=str(tokenizer_path),
        cleaned_dir=str(cleaned_dir),
        sft_steps=4,
        dpo_steps=4,
        batch_size=4,
        eval_interval=2,
        max_train=24,
        max_eval=12,
        max_new_tokens=4,
        max_pairs=12,
        lr=1e-2,
        dpo_lr=1e-2,
        device="cpu",
    )
    assert set(results) == {
        "config",
        "sft",
        "dpo",
        "comparison",
        "samples",
    }
    assert results["config"]["n_train_pairs"] == 12
    assert results["config"]["n_eval_pairs"] == 12
    for section in ("sft", "dpo"):
        assert 0.0 <= results[section]["accuracy"] <= 1.0
        assert math.isfinite(results[section]["target_loss"])
        assert 0.0 <= results[section]["preference_accuracy"] <= 1.0
        assert math.isfinite(results[section]["mean_margin"])
    assert 0.0 <= results["dpo"]["win_rate_vs_sft"] <= 1.0
    assert 0.0 <= results["dpo"]["tie_rate"] <= 1.0
    assert math.isfinite(results["dpo"]["dpo_loss"])
    assert 0.0 <= results["dpo"]["implicit_reward_accuracy"] <= 1.0
    assert [point["step"] for point in results["sft"]["curve"]] == [0, 2, 4]
    assert [point["step"] for point in results["dpo"]["curve"]] == [0, 2, 4]
    assert results["dpo"]["curve"][0]["train_loss"] is None
    for point in results["dpo"]["curve"][1:]:
        assert point["train_loss"] is not None
        assert math.isfinite(point["train_loss"])
        assert 0.0 <= point["eval_preference_accuracy"] <= 1.0
    assert results["comparison"]["accuracy_delta"] == pytest.approx(
        results["dpo"]["accuracy"] - results["sft"]["accuracy"]
    )
    assert results["comparison"]["win_rate_vs_sft"] == pytest.approx(
        results["dpo"]["win_rate_vs_sft"]
    )
    assert 0 < len(results["samples"]) <= 8


def test_run_grpo_end_to_end(tmp_path):
    (
        cleaned_dir,
        tokenizer_path,
        checkpoint_path,
        _,
        _,
        _,
        _,
    ) = _build_tiny_assets(tmp_path)
    results = run_grpo(
        base_checkpoint=str(checkpoint_path),
        tokenizer_path=str(tokenizer_path),
        cleaned_dir=str(cleaned_dir),
        init_steps=4,
        grpo_iters=3,
        prompts_per_iter=2,
        group_size=2,
        epochs_per_iter=1,
        max_new_tokens=4,
        max_train=24,
        max_eval=12,
        eval_prompts=4,
        batch_size=4,
        eval_interval=2,
        lr=1e-2,
        init_lr=1e-2,
        device="cpu",
    )
    assert set(results) == {
        "config",
        "init_sft",
        "before",
        "after",
        "comparison",
        "updates",
        "skipped_iterations",
        "curve",
        "samples",
    }
    assert results["config"]["grpo_iters"] == 3
    assert results["config"]["group_size"] == 2
    assert results["config"]["eval_prompts"] == 4
    assert results["init_sft"] is not None
    assert results["init_sft"]["best_step"] in (2, 4)
    for section in ("before", "after"):
        assert 0.0 <= results[section]["name_accuracy"] <= 1.0
        assert math.isfinite(results[section]["name_target_loss"])
        assert 0.0 <= results[section]["sampled_reward"] <= 1.0
        assert results[section]["sampled_group_std"] >= 0.0
        assert results[section]["mean_kl_to_ref"] >= 0.0
    assert results["before"]["mean_kl_to_ref"] == 0.0
    assert len(results["curve"]) == 3
    assert results["updates"] + results["skipped_iterations"] * 1 == 3
    for point in results["curve"]:
        assert 0.0 <= point["mean_reward"] <= 1.0
        assert point["mean_group_std"] >= 0.0
        if point["skipped"]:
            assert point["loss"] is None
        else:
            assert math.isfinite(point["loss"])
            assert point["mean_kl"] >= 0.0
    assert results["comparison"]["accuracy_delta"] == pytest.approx(
        results["after"]["name_accuracy"] - results["before"]["name_accuracy"]
    )
    assert len(results["samples"]) == 4


def test_run_grpo_update_path_with_mixed_rewards(tmp_path, monkeypatch):
    (
        cleaned_dir,
        tokenizer_path,
        checkpoint_path,
        _,
        tokenizer,
        train_text,
        val_text,
    ) = _build_tiny_assets(tmp_path)
    task = build_name_task(
        train_text,
        val_text,
        tokenizer,
        block_size=64,
        max_train=24,
        max_eval=12,
        seed=1337,
    )
    answer_by_prompt = {
        tuple(example["prompt_ids"]): example["answer"]
        for example in task["train"] + task["eval"]
    }
    wrong_ids = tokenizer.encode(" Wrong")

    def fake_sample(model, prompts_ids, **kwargs):
        completions = []
        for index, prompt_ids in enumerate(prompts_ids):
            if index % 2 == 0:
                answer = answer_by_prompt[tuple(prompt_ids)]
                completions.append(tokenizer.encode(f" {answer}"))
            else:
                completions.append(list(wrong_ids))
        return completions

    monkeypatch.setattr(post_training, "batched_sample_generate", fake_sample)
    results = run_grpo(
        base_checkpoint=str(checkpoint_path),
        tokenizer_path=str(tokenizer_path),
        cleaned_dir=str(cleaned_dir),
        init_steps=2,
        grpo_iters=2,
        prompts_per_iter=2,
        group_size=2,
        epochs_per_iter=2,
        max_new_tokens=4,
        max_train=24,
        max_eval=12,
        eval_prompts=2,
        batch_size=4,
        eval_interval=2,
        lr=1e-2,
        init_lr=1e-2,
        device="cpu",
    )
    assert results["skipped_iterations"] == 0
    assert results["updates"] == 4
    assert all(not point["skipped"] for point in results["curve"])
    for point in results["curve"]:
        assert point["mean_reward"] == pytest.approx(0.5)
        assert point["nonzero_advantage_fraction"] == 1.0
        assert point["mean_group_std"] == pytest.approx(0.5)
        assert math.isfinite(point["loss"])
        assert point["mean_kl"] >= 0.0
        assert point["mean_ratio"] > 0.0


def test_run_post_training_end_to_end(tmp_path):
    (
        cleaned_dir,
        tokenizer_path,
        checkpoint_path,
        data_dir,
        _,
        _,
        _,
    ) = _build_tiny_assets(tmp_path)
    results_path = tmp_path / "reports" / "phase9_post_training_results.json"
    results = run_post_training(
        base_checkpoint=str(checkpoint_path),
        tokenizer_path=str(tokenizer_path),
        cleaned_dir=str(cleaned_dir),
        data_dir=str(data_dir),
        results_path=str(results_path),
        full_steps=2,
        lora_steps=2,
        sft_steps=2,
        dpo_steps=2,
        grpo_init_steps=2,
        grpo_iters=2,
        grpo_prompts_per_iter=2,
        grpo_group_size=2,
        grpo_epochs=1,
        grpo_max_new_tokens=4,
        grpo_eval_prompts=2,
        batch_size=4,
        eval_interval=1,
        max_train=16,
        max_eval=8,
        max_new_tokens=4,
        max_pairs=8,
        val_batches=1,
        val_batch_size=2,
        lr=1e-2,
        dpo_lr=1e-2,
        grpo_lr=1e-2,
        grpo_init_lr=1e-2,
        device="cpu",
    )
    assert results_path.exists()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload == results
    assert set(payload) == {
        "verdict",
        "summary",
        "config",
        "task",
        "full_finetune",
        "lora",
        "dpo",
        "grpo",
    }
    assert isinstance(payload["verdict"], str) and payload["verdict"]
    assert payload["task"]["name"] == "name_extraction"
    assert payload["task"]["n_train"] == 16
    assert payload["task"]["n_eval"] == 8
    summary = payload["summary"]
    assert summary["full_finetune_name_accuracy"] == pytest.approx(
        payload["full_finetune"]["after"]["name_accuracy"]
    )
    assert summary["full_finetune_forgetting_delta"] == pytest.approx(
        payload["full_finetune"]["forgetting"]["val_loss_delta"]
    )
    assert summary["lora_name_accuracy"] == pytest.approx(
        payload["lora"]["after"]["name_accuracy"]
    )
    assert summary["lora_forgetting_delta"] == pytest.approx(
        payload["lora"]["forgetting"]["val_loss_delta"]
    )
    assert summary["dpo_sft_accuracy"] == pytest.approx(
        payload["dpo"]["sft"]["accuracy"]
    )
    assert summary["dpo_accuracy"] == pytest.approx(
        payload["dpo"]["dpo"]["accuracy"]
    )
    assert summary["dpo_win_rate_vs_sft"] == pytest.approx(
        payload["dpo"]["dpo"]["win_rate_vs_sft"]
    )
    assert summary["grpo_accuracy_before"] == pytest.approx(
        payload["grpo"]["before"]["name_accuracy"]
    )
    assert summary["grpo_accuracy_after"] == pytest.approx(
        payload["grpo"]["after"]["name_accuracy"]
    )
    assert summary["grpo_skipped_iterations"] == payload["grpo"]["skipped_iterations"]
    assert payload["config"]["full_steps"] == 2
    assert payload["config"]["dpo_steps"] == 2
    assert payload["config"]["grpo_iters"] == 2
    assert payload["config"]["device"] == "cpu"


def test_run_post_training_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.txt"):
        run_post_training(cleaned_dir=str(tmp_path / "missing"), device="cpu")
    with pytest.raises(FileNotFoundError, match="tokenizer"):
        cleaned_dir = tmp_path / "cleaned"
        cleaned_dir.mkdir()
        (cleaned_dir / "train.txt").write_text("hello", encoding="utf-8")
        (cleaned_dir / "val.txt").write_text("world", encoding="utf-8")
        run_post_training(
            cleaned_dir=str(cleaned_dir),
            tokenizer_path=str(tmp_path / "missing_tokenizer.json"),
            device="cpu",
        )


def test_main_reports_missing_files(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        main(["--cleaned-dir", str(tmp_path / "missing"), "--device", "cpu"])
    assert "tiny_llm.clean" in str(excinfo.value)


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.base_checkpoint == "checkpoints/phase2/clean/best.pt"
    assert args.tokenizer == "data/phase2/tokenizer.json"
    assert args.cleaned_dir == "data/cleaned"
    assert args.data_dir == "data/phase2/clean"
    assert args.results == "reports/phase9_post_training_results.json"
    assert args.full_steps == 300
    assert args.lora_steps == 300
    assert args.sft_steps == 300
    assert args.dpo_steps == 100
    assert args.grpo_init_steps == 100
    assert args.grpo_iters == 30
    assert args.grpo_prompts_per_iter == 4
    assert args.grpo_group_size == 4
    assert args.grpo_epochs == 2
    assert args.grpo_max_new_tokens == 8
    assert args.grpo_temperature == 1.0
    assert args.grpo_top_k == 0
    assert args.grpo_top_p == 0.95
    assert args.grpo_lr == 5e-4
    assert args.grpo_init_lr == 1e-3
    assert args.grpo_kl_beta == 0.05
    assert args.grpo_clip_eps == 0.2
    assert args.grpo_eval_prompts == 32
    assert args.batch_size == 16
    assert args.lr == 1e-3
    assert args.dpo_lr == 2e-5
    assert args.dpo_beta == 0.1
    assert args.weight_decay == 0.0
    assert args.eval_interval == 100
    assert args.max_train == 4000
    assert args.max_eval == 1000
    assert args.max_new_tokens == 8
    assert args.max_pairs == 1000
    assert args.val_batches == 50
    assert args.val_batch_size == 32
    assert args.seed == 1337
    assert args.device == "auto"
