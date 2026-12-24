"""Tests for the Phase 9 multi-LoRA serving module."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tiny_llm.config import ModelConfig
from tiny_llm.lora import (
    apply_lora,
    lora_parameters,
    lora_state_dict,
    save_lora,
)
from tiny_llm.model import GPT
from tiny_llm.multi_lora import (
    AdapterSpec,
    MultiLoRAServer,
    ServeRequest,
    SingleAdapterServer,
    _make_lora_model,
    build_adapter_variants,
    build_parser,
    load_adapter_payload,
    main,
    run_multi_lora_benchmark,
)
from tiny_llm.tasks import build_name_task
from tiny_llm.tokenizer import BPETokenizer

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 ."


class CharTokenizer:
    """Invertible 64-token character tokenizer for tiny-model tests."""

    vocab_size = 64

    def __init__(self) -> None:
        self._to_id = {ch: i for i, ch in enumerate(ALPHABET)}

    def encode(self, text: str) -> list[int]:
        return [self._to_id.get(ch, 0) for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(ALPHABET[int(i) % 64] for i in ids)


@pytest.fixture(scope="module")
def tiny_cfg():
    return ModelConfig(
        vocab_size=64,
        block_size=64,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )


@pytest.fixture(scope="module")
def base_model(tiny_cfg):
    torch.manual_seed(0)
    return GPT(tiny_cfg).eval()


@pytest.fixture(scope="module")
def char_tokenizer():
    return CharTokenizer()


@pytest.fixture(scope="module")
def adapter_payload(tiny_cfg):
    torch.manual_seed(1)
    model = GPT(tiny_cfg).eval()
    apply_lora(
        model, r=4, alpha=8.0, target_modules=("qkv", "proj", "fc")
    )
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for param in lora_parameters(model):
            param.copy_(torch.randn(param.shape, generator=generator) * 0.05)
    return {
        "lora": {
            key: tensor.detach().clone()
            for key, tensor in lora_state_dict(model).items()
        },
        "config": {
            "r": 4,
            "alpha": 8.0,
            "dropout": 0.0,
            "target_modules": ["qkv", "proj", "fc"],
        },
    }


@pytest.fixture(scope="module")
def examples(char_tokenizer):
    result = []
    for i in range(4):
        prompt_ids = char_tokenizer.encode(
            "the quick brown fox jumps over the lazy dog"
        )[:16]
        target_ids = char_tokenizer.encode("x")[:1]
        result.append(
            {
                "prompt": "the quick brown fox jumps over the lazy dog",
                "answer": "x",
                "prompt_ids": prompt_ids,
                "target_ids": target_ids,
                "input_ids": prompt_ids + target_ids,
                "labels": [-100] * len(prompt_ids) + target_ids,
            }
        )
    return result


def test_load_adapter_payload_and_variants(adapter_payload, tmp_path):
    path = tmp_path / "adapter.pt"
    torch.save(adapter_payload, path)
    loaded = load_adapter_payload(path)
    assert set(loaded) == {"lora", "config"}
    assert loaded["config"] == adapter_payload["config"]

    variants = build_adapter_variants(loaded, seed=1337)
    assert list(variants) == [
        "name_v1",
        "name_half",
        "name_strong",
        "name_perturbed",
    ]
    base_state = loaded["lora"]
    for name, spec in variants.items():
        assert isinstance(spec, AdapterSpec)
        assert spec.name == name
        assert set(spec.state) == set(base_state)
        assert spec.num_params() == sum(
            tensor.numel() for tensor in base_state.values()
        )
        assert spec.memory_bytes() > 0
        for key, tensor in spec.state.items():
            assert tensor.shape == base_state[key].shape
            assert tensor.dtype == base_state[key].dtype

    assert torch.equal(variants["name_v1"].state["blocks.0.attn.qkv.A"], base_state["blocks.0.attn.qkv.A"])
    assert torch.equal(variants["name_v1"].state["blocks.0.attn.qkv.B"], base_state["blocks.0.attn.qkv.B"])
    assert torch.allclose(
        variants["name_half"].state["blocks.0.attn.qkv.B"],
        base_state["blocks.0.attn.qkv.B"] * 0.5,
    )
    assert torch.allclose(
        variants["name_strong"].state["blocks.0.attn.qkv.B"],
        base_state["blocks.0.attn.qkv.B"] * 1.5,
    )
    assert torch.equal(
        variants["name_half"].state["blocks.0.attn.qkv.A"],
        base_state["blocks.0.attn.qkv.A"],
    )
    assert not torch.allclose(
        variants["name_perturbed"].state["blocks.0.attn.qkv.B"],
        base_state["blocks.0.attn.qkv.B"],
    )
    assert torch.equal(
        variants["name_perturbed"].state["blocks.0.attn.qkv.A"],
        base_state["blocks.0.attn.qkv.A"],
    )
    assert variants["name_half"].config["scale"] == 0.5
    assert variants["name_strong"].config["scale"] == 1.5
    assert variants["name_perturbed"].config["perturb_std"] == 0.02
    assert variants["name_half"].derived_from == "name_v1"

    again = build_adapter_variants(loaded, seed=1337)
    assert torch.equal(
        variants["name_perturbed"].state["blocks.0.attn.qkv.B"],
        again["name_perturbed"].state["blocks.0.attn.qkv.B"],
    )


def test_load_adapter_payload_validation(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_adapter_payload(tmp_path / "missing.pt")
    bad = tmp_path / "bad.pt"
    torch.save({"lora": {}}, bad)
    with pytest.raises(ValueError):
        load_adapter_payload(bad)
    bad2 = tmp_path / "bad2.pt"
    torch.save({"lora": [], "config": {}}, bad2)
    with pytest.raises(ValueError):
        load_adapter_payload(bad2)


def test_multi_lora_server_routing_and_switching(
    base_model, adapter_payload, char_tokenizer
):
    variants = build_adapter_variants(adapter_payload, seed=1337)
    shared_model = _make_lora_model(
        base_model, variants["name_v1"], torch.device("cpu"), torch.float32
    )
    server = MultiLoRAServer(
        shared_model, variants, tokenizer=char_tokenizer, device="cpu"
    )
    assert server.adapter_names == [
        "name_v1",
        "name_half",
        "name_strong",
        "name_perturbed",
    ]
    prompt_ids = char_tokenizer.encode("the quick brown fox")[:8]

    first = server.generate(prompt_ids, "name_v1", max_new_tokens=4)
    assert first.switched is True
    assert first.switch_s > 0
    assert first.adapter == "name_v1"
    assert len(first.output_ids) == 4
    assert first.text == char_tokenizer.decode(first.output_ids)
    assert server.switch_count == 1
    assert server.active_adapter == "name_v1"

    second = server.generate(prompt_ids, "name_v1", max_new_tokens=4)
    assert second.switched is False
    assert second.switch_s == 0.0
    assert second.output_ids == first.output_ids
    assert server.switch_count == 1
    assert server.cache_hits == 1

    third = server.generate(prompt_ids, "name_half", max_new_tokens=4)
    assert third.switched is True
    assert server.switch_count == 2
    assert server.active_adapter == "name_half"
    assert len(third.output_ids) == 4

    stats = server.stats()
    assert stats["switch_count"] == 2
    assert stats["cache_hits"] == 1
    assert stats["request_count"] == 3
    assert stats["active_adapter"] == "name_half"
    assert stats["switch_time_total_ms"] >= 0.0

    with torch.no_grad():
        server.set_adapter("name_v1")
        logits_v1, _ = shared_model(torch.tensor([prompt_ids]))
        server.set_adapter("name_half")
        logits_half, _ = shared_model(torch.tensor([prompt_ids]))
    assert not torch.allclose(logits_v1, logits_half)

    with pytest.raises(KeyError):
        server.generate(prompt_ids, "missing", max_new_tokens=4)
    with pytest.raises(ValueError):
        server.generate([], "name_v1", max_new_tokens=4)
    with pytest.raises(ValueError):
        server.generate(
            prompt_ids,
            "name_v1",
            max_new_tokens=shared_model.cfg.block_size,
        )

    memory = server.memory_bytes()
    assert memory["base_model_bytes"] > 0
    assert memory["adapter_bytes"] == sum(
        spec.memory_bytes() for spec in variants.values()
    )
    assert memory["total_bytes"] == (
        memory["base_model_bytes"] + memory["adapter_bytes"]
    )


def test_multi_lora_server_serve_grouped_and_interleaved(
    base_model, adapter_payload, char_tokenizer, examples
):
    variants = build_adapter_variants(adapter_payload, seed=1337)
    shared_model = _make_lora_model(
        base_model, variants["name_v1"], torch.device("cpu"), torch.float32
    )
    names = list(variants)
    requests = []
    for i in range(2):
        for name in names:
            requests.append(
                ServeRequest(
                    prompt_ids=list(examples[i]["prompt_ids"]),
                    adapter=name,
                    max_new_tokens=4,
                    prompt_index=i,
                )
            )

    interleaved_server = MultiLoRAServer(
        shared_model, variants, tokenizer=char_tokenizer, device="cpu"
    )
    interleaved = interleaved_server.serve(requests, group_by_adapter=False)
    assert len(interleaved) == len(requests)
    assert interleaved_server.switch_count == len(requests)
    assert interleaved_server.cache_hits == 0
    assert [result.adapter for result in interleaved] == [
        request.adapter for request in requests
    ]

    grouped_server = MultiLoRAServer(
        shared_model, variants, tokenizer=char_tokenizer, device="cpu"
    )
    grouped = grouped_server.serve(requests, group_by_adapter=True)
    assert len(grouped) == len(requests)
    assert grouped_server.switch_count == len(names)
    assert grouped_server.cache_hits == len(requests) - len(names)
    assert [result.adapter for result in grouped] == [
        request.adapter for request in requests
    ]
    assert [result.output_ids for result in grouped] == [
        result.output_ids for result in interleaved
    ]

    dedicated_models = {
        name: _make_lora_model(
            base_model, variants[name], torch.device("cpu"), torch.float32
        )
        for name in names
    }
    dedicated_servers = {
        name: SingleAdapterServer(model, tokenizer=char_tokenizer)
        for name, model in dedicated_models.items()
    }
    for request, result in zip(requests, interleaved):
        dedicated = dedicated_servers[request.adapter].generate(
            request.prompt_ids, max_new_tokens=4
        )
        assert result.output_ids == dedicated.output_ids
        assert result.text == dedicated.text


def test_run_multi_lora_benchmark_tiny_schema(
    base_model, adapter_payload, char_tokenizer, examples, tmp_path
):
    results_path = tmp_path / "multi_lora.json"
    results = run_multi_lora_benchmark(
        checkpoint="tiny",
        tokenizer_path="tiny-tokenizer",
        adapter_path="tiny-adapter",
        cleaned_dir="tiny-cleaned",
        device="cpu",
        max_new_tokens=4,
        requests_per_adapter=2,
        eval_limit=4,
        switch_iters=5,
        repeat=1,
        seed=1337,
        results_path=results_path,
        model=base_model,
        tokenizer=char_tokenizer,
        adapter_payload=adapter_payload,
        examples=examples,
    )
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == results
    assert isinstance(results["verdict"], str) and results["verdict"]
    assert set(results) == {
        "verdict",
        "summary",
        "config",
        "adapters",
        "evaluation",
        "benchmark",
        "verification",
        "memory",
        "samples",
        "notes",
    }
    summary = results["summary"]
    assert summary["device"] == "cpu"
    assert summary["num_adapters"] == 4
    assert summary["num_requests"] == 8
    assert summary["requests_per_adapter"] == 2
    assert summary["max_new_tokens"] == 4
    assert summary["outputs_match"] is True
    assert summary["exact_match_rate"] == 1.0
    assert summary["switch_count_interleaved"] == 8
    assert summary["switch_count_grouped"] == 4
    assert summary["mean_switch_ms"] >= 0.0
    assert summary["memory_saving_ratio"] > 1.0
    assert summary["multi_lora_switch_throughput_tok_s"] > 0
    assert summary["multi_lora_grouped_throughput_tok_s"] > 0
    assert summary["single_adapter_dedicated_throughput_tok_s"] > 0
    assert summary["single_adapter_shared_throughput_tok_s"] > 0
    assert set(results["adapters"]) == {
        "name_v1",
        "name_half",
        "name_strong",
        "name_perturbed",
    }
    assert set(results["evaluation"]) == set(results["adapters"])
    for entry in results["evaluation"].values():
        assert entry["n_examples"] == 4
        assert 0.0 <= entry["accuracy"] <= 1.0
        assert entry["target_loss"] >= 0.0
    assert set(results["benchmark"]) == {
        "multi_lora_switching",
        "multi_lora_grouped",
        "single_adapter_dedicated",
        "single_adapter_shared",
        "switch_microbench",
    }
    assert results["benchmark"]["multi_lora_switching"]["switches"] == 8
    assert results["benchmark"]["multi_lora_grouped"]["switches"] == 4
    assert results["benchmark"]["single_adapter_dedicated"]["switches"] == 0
    assert results["benchmark"]["single_adapter_shared"]["switches"] == 0
    assert results["benchmark"]["switch_microbench"]["iters"] == 5
    assert results["benchmark"]["switch_microbench"]["bytes_per_switch"] > 0
    for key in (
        "switching_vs_dedicated",
        "grouped_vs_dedicated",
        "shared_vs_dedicated",
    ):
        assert results["verification"][key]["all_match"] is True
        assert results["verification"][key]["exact_match_rate"] == 1.0
    assert results["memory"]["dedicated_total_bytes"] > results["memory"]["total_bytes"]
    assert len(results["samples"]) == 8
    assert results["config"]["repeat"] == 1
    assert results["config"]["eval_examples"] == 4


def test_run_multi_lora_benchmark_validation(
    base_model, adapter_payload, char_tokenizer, examples, tmp_path
):
    results_path = tmp_path / "x.json"
    with pytest.raises(ValueError, match="max_new_tokens"):
        run_multi_lora_benchmark(
            max_new_tokens=-1,
            model=base_model,
            tokenizer=char_tokenizer,
            adapter_payload=adapter_payload,
            examples=examples,
            results_path=results_path,
        )
    with pytest.raises(ValueError, match="requests_per_adapter"):
        run_multi_lora_benchmark(
            requests_per_adapter=0,
            model=base_model,
            tokenizer=char_tokenizer,
            adapter_payload=adapter_payload,
            examples=examples,
            results_path=results_path,
        )
    with pytest.raises(ValueError, match="eval_limit"):
        run_multi_lora_benchmark(
            eval_limit=-1,
            model=base_model,
            tokenizer=char_tokenizer,
            adapter_payload=adapter_payload,
            examples=examples,
            results_path=results_path,
        )
    with pytest.raises(ValueError, match="switch_iters"):
        run_multi_lora_benchmark(
            switch_iters=0,
            model=base_model,
            tokenizer=char_tokenizer,
            adapter_payload=adapter_payload,
            examples=examples,
            results_path=results_path,
        )
    with pytest.raises(ValueError, match="repeat"):
        run_multi_lora_benchmark(
            repeat=0,
            model=base_model,
            tokenizer=char_tokenizer,
            adapter_payload=adapter_payload,
            examples=examples,
            results_path=results_path,
        )
    with pytest.raises(ValueError, match="examples"):
        run_multi_lora_benchmark(
            requests_per_adapter=5,
            model=base_model,
            tokenizer=char_tokenizer,
            adapter_payload=adapter_payload,
            examples=examples,
            results_path=results_path,
        )


def test_build_parser_defaults_and_flags():
    parser = build_parser()
    args = parser.parse_args([])
    assert args.checkpoint == "checkpoints/phase2/clean/best.pt"
    assert args.tokenizer == "data/phase2/tokenizer.json"
    assert args.adapter == "checkpoints/phase3/lora/adapter.pt"
    assert args.cleaned_dir == "data/cleaned"
    assert args.device == "auto"
    assert args.max_new_tokens == 8
    assert args.requests_per_adapter == 8
    assert args.eval_limit == 128
    assert args.switch_iters == 50
    assert args.repeat == 5
    assert args.seed == 1337
    assert args.results == "reports/phase9_multi_lora_results.json"
    args = parser.parse_args(
        [
            "--checkpoint",
            "ckpt.pt",
            "--tokenizer",
            "tok.json",
            "--adapter",
            "adapter.pt",
            "--cleaned-dir",
            "cleaned",
            "--device",
            "cpu",
            "--max-new-tokens",
            "4",
            "--requests-per-adapter",
            "2",
            "--eval-limit",
            "8",
            "--switch-iters",
            "5",
            "--repeat",
            "1",
            "--seed",
            "9",
            "--results",
            "out.json",
        ]
    )
    assert args.checkpoint == "ckpt.pt"
    assert args.tokenizer == "tok.json"
    assert args.adapter == "adapter.pt"
    assert args.cleaned_dir == "cleaned"
    assert args.device == "cpu"
    assert args.max_new_tokens == 4
    assert args.requests_per_adapter == 2
    assert args.eval_limit == 8
    assert args.switch_iters == 5
    assert args.repeat == 1
    assert args.seed == 9
    assert args.results == "out.json"


def test_main_tiny_checkpoint(tmp_path):
    docs = []
    names = ["Mia", "Leo", "Zoe", "Max", "Ada", "Sam", "Ivy", "Ben"]
    for i, name in enumerate(names):
        docs.append(
            f"Once upon a time there was a child named {name}. "
            f"Story number {i} was happy and fun."
        )
    text = "<|endoftext|>".join(docs) + "<|endoftext|>"
    tokenizer = BPETokenizer.train(text, vocab_size=300)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    cleaned_dir = tmp_path / "cleaned"
    cleaned_dir.mkdir()
    (cleaned_dir / "train.txt").write_text(text, encoding="utf-8")
    (cleaned_dir / "val.txt").write_text(text, encoding="utf-8")

    cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=128,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )
    torch.manual_seed(0)
    base = GPT(cfg).eval()
    checkpoint_path = tmp_path / "best.pt"
    torch.save(
        {"model": base.state_dict(), "model_config": cfg.__dict__},
        checkpoint_path,
    )
    torch.manual_seed(1)
    lora_model = GPT(cfg).eval()
    apply_lora(
        lora_model, r=4, alpha=8.0, target_modules=("qkv", "proj", "fc")
    )
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for param in lora_parameters(lora_model):
            param.copy_(torch.randn(param.shape, generator=generator) * 0.05)
    adapter_path = tmp_path / "adapter.pt"
    save_lora(
        lora_model,
        adapter_path,
        {
            "r": 4,
            "alpha": 8.0,
            "dropout": 0.0,
            "target_modules": ["qkv", "proj", "fc"],
        },
    )
    results_path = tmp_path / "results.json"
    code = main(
        [
            "--checkpoint",
            str(checkpoint_path),
            "--tokenizer",
            str(tokenizer_path),
            "--adapter",
            str(adapter_path),
            "--cleaned-dir",
            str(cleaned_dir),
            "--device",
            "cpu",
            "--max-new-tokens",
            "2",
            "--requests-per-adapter",
            "1",
            "--eval-limit",
            "2",
            "--switch-iters",
            "2",
            "--repeat",
            "1",
            "--seed",
            "1337",
            "--results",
            str(results_path),
        ]
    )
    assert code == 0
    assert results_path.exists()
    results = json.loads(results_path.read_text(encoding="utf-8"))
    assert results["summary"]["outputs_match"] is True
    assert results["summary"]["num_adapters"] == 4
    assert results["summary"]["num_requests"] == 4


def test_main_blocked_writes_json(tmp_path):
    results_path = tmp_path / "blocked.json"
    with pytest.raises(SystemExit):
        main(
            [
                "--checkpoint",
                str(tmp_path / "missing.pt"),
                "--tokenizer",
                str(tmp_path / "missing_tokenizer.json"),
                "--adapter",
                str(tmp_path / "missing_adapter.pt"),
                "--device",
                "cpu",
                "--results",
                str(results_path),
            ]
        )
    assert results_path.exists()
    results = json.loads(results_path.read_text(encoding="utf-8"))
    assert results["blocked"] is True
    assert "missing_tokenizer.json" in results["blocker"]
    assert results["verdict"].startswith("blocked:")
    assert results["summary"]["blocked"] is True


def test_synthetic_checkpoint_smoke(tmp_path):
    names = ["Mia", "Leo", "Zoe", "Max", "Ada", "Sam", "Ivy", "Ben"]
    docs = [
        f"Once upon a time there was a child named {name}. "
        f"Story number {i} was happy and fun."
        for i, name in enumerate(names)
    ]
    text = "<|endoftext|>".join(docs) + "<|endoftext|>"
    tokenizer = BPETokenizer.train(text, vocab_size=300)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=128,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )
    torch.manual_seed(0)
    base = GPT(cfg).eval()
    checkpoint = tmp_path / "best.pt"
    torch.save(
        {"model": base.state_dict(), "model_config": cfg.__dict__},
        checkpoint,
    )
    torch.manual_seed(1)
    lora_model = GPT(cfg).eval()
    apply_lora(lora_model, r=4, alpha=8.0, target_modules=("qkv", "proj", "fc"))
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for param in lora_parameters(lora_model):
            param.copy_(torch.randn(param.shape, generator=generator) * 0.05)
    adapter_path = tmp_path / "adapter.pt"
    save_lora(
        lora_model,
        adapter_path,
        {
            "r": 4,
            "alpha": 8.0,
            "dropout": 0.0,
            "target_modules": ["qkv", "proj", "fc"],
        },
    )
    task = build_name_task(
        text,
        text,
        tokenizer,
        block_size=128,
        max_train=8,
        max_eval=8,
        seed=1337,
    )
    examples = task["eval"]
    results_path = tmp_path / "real_multi_lora.json"
    results = run_multi_lora_benchmark(
        checkpoint=checkpoint,
        tokenizer_path=tokenizer_path,
        adapter_path=adapter_path,
        device="cpu",
        max_new_tokens=4,
        requests_per_adapter=1,
        eval_limit=4,
        switch_iters=3,
        repeat=1,
        seed=1337,
        results_path=results_path,
        tokenizer=tokenizer,
        examples=examples,
    )
    assert results_path.exists()
    summary = results["summary"]
    assert summary["outputs_match"] is True
    assert summary["exact_match_rate"] == 1.0
    assert summary["memory_saving_ratio"] > 1.0
    assert summary["num_adapters"] == 4
    assert summary["num_requests"] == 4
    assert results["evaluation"]["name_v1"]["n_examples"] == 4
