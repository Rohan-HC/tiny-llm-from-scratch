"""Activation patching and residual-stream capture for tiny-llm circuits.

The helpers in this module run a :class:`~tiny_llm.model.GPT` model while
capturing or replacing the residual stream after selected transformer blocks.
They are used to localise the repeated-sentence copying circuit: capture the
clean residual after a layer, patch it into a corrupt run (or vice versa), and
measure how much of the clean second-copy accuracy is recovered.
"""

from __future__ import annotations

import numbers
from collections.abc import Iterable, Mapping, Sequence

import torch

from .model import GPT

_INTEGER_DTYPES = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
)


def _validate_layer_indices(model: GPT, layers: Iterable[int] | None) -> list[int]:
    """Validate and deduplicate layer indices, preserving order."""
    n_layer = len(model.blocks)
    if layers is None:
        return list(range(n_layer))
    try:
        raw_layers = list(layers)
    except TypeError as exc:
        raise ValueError("layers must be an iterable of layer indices") from exc
    result: list[int] = []
    seen: set[int] = set()
    for layer in raw_layers:
        if isinstance(layer, bool) or not isinstance(layer, numbers.Integral):
            raise ValueError(f"layer index must be an int, got {layer!r}")
        index = int(layer)
        if not 0 <= index < n_layer:
            raise ValueError(
                f"layer index {index} is out of range for model with "
                f"{n_layer} layers"
            )
        if index not in seen:
            seen.add(index)
            result.append(index)
    return result


def _coerce_lengths(
    lengths: Sequence[int] | torch.Tensor, batch_size: int
) -> list[int]:
    """Validate per-row sentence lengths and return a list of ints."""
    if isinstance(lengths, torch.Tensor):
        if lengths.ndim != 1:
            raise ValueError(
                f"lengths must be 1D, got shape {tuple(lengths.shape)}"
            )
        if lengths.dtype not in _INTEGER_DTYPES:
            raise ValueError(
                f"lengths must be an integer tensor, got {lengths.dtype}"
            )
        raw_lengths = lengths.tolist()
    else:
        try:
            raw_lengths = list(lengths)
        except TypeError as exc:
            raise ValueError("lengths must be a sequence of ints") from exc
    if len(raw_lengths) != batch_size:
        raise ValueError(
            f"lengths must have length {batch_size}, got {len(raw_lengths)}"
        )
    result: list[int] = []
    for i, value in enumerate(raw_lengths):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise ValueError(f"lengths[{i}] must be an int, got {value!r}")
        result.append(int(value))
    return result


def _validate_seq(seq: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Move ``seq`` to ``device`` and validate its shape and dtype."""
    seq = torch.as_tensor(seq, device=device)
    if seq.ndim != 2:
        raise ValueError(
            f"seq must be 2D (batch, seq_len), got shape {tuple(seq.shape)}"
        )
    if seq.shape[1] < 2:
        raise ValueError(
            f"seq must contain at least 2 tokens, got {seq.shape[1]}"
        )
    if seq.dtype not in _INTEGER_DTYPES:
        raise ValueError(f"seq must be an integer tensor, got {seq.dtype}")
    return seq


def _position_mask(
    lengths: Sequence[int],
    input_len: int,
    positions: str,
    device: torch.device,
) -> torch.Tensor:
    """Build a ``(B, T)`` boolean mask for the selected residual positions."""
    mask = torch.zeros(
        (len(lengths), input_len), dtype=torch.bool, device=device
    )
    if positions == "all":
        mask.fill_(True)
        return mask
    for i, length in enumerate(lengths):
        if positions == "first":
            mask[i, :length] = True
        else:
            mask[i, length - 1 : 2 * length - 1] = True
    return mask


def _second_copy_accuracies(
    logits: torch.Tensor,
    targets: torch.Tensor,
    lengths: Sequence[int],
) -> list[float]:
    """Per-row top-1 accuracy on second-copy tokens ``t in [L, 2L)`` from ``t - 1``."""
    predictions = logits.argmax(dim=-1)
    targets = targets.to(device=logits.device)
    accuracies: list[float] = []
    for i, length in enumerate(lengths):
        predicted = predictions[i, length - 1 : 2 * length - 1]
        target = targets[i, length : 2 * length]
        accuracies.append(float((predicted == target).float().mean().item()))
    return accuracies


def _as_token_tensor(value, device: torch.device, name: str) -> torch.Tensor:
    """Convert a token sequence to a 2D long tensor on ``device``."""
    tensor = torch.as_tensor(value, device=device)
    if tensor.ndim != 2:
        raise ValueError(
            f"{name} must be 2D (batch, seq_len), got shape {tuple(tensor.shape)}"
        )
    if tensor.dtype not in _INTEGER_DTYPES:
        raise ValueError(
            f"{name} must be an integer tensor, got {tensor.dtype}"
        )
    return tensor.long()


def capture_residuals(
    model: GPT,
    seq: torch.Tensor,
    layers: Iterable[int],
    device: str | torch.device,
) -> dict[int, torch.Tensor]:
    """Capture block-output residuals for ``layers`` on ``seq[:, :-1]``.

    Runs ``model(seq[:, :-1])`` under ``torch.no_grad()`` with forward hooks
    on ``model.blocks[layer]`` for each requested layer. Returns a dict mapping
    each layer index to a detached clone of that block's output residual of
    shape ``(B, T, C)``, where ``T = seq.shape[1] - 1``. Hooks are always
    removed before returning.
    """
    device = torch.device(device)
    seq = _validate_seq(seq, device)
    layer_list = _validate_layer_indices(model, layers)
    residuals: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(layer: int):
        def hook(module, inputs, output):
            residuals[layer] = output.detach().clone()

        return hook

    try:
        for layer in layer_list:
            handles.append(
                model.blocks[layer].register_forward_hook(make_hook(layer))
            )
        with torch.no_grad():
            model(seq[:, :-1])
    finally:
        for handle in handles:
            handle.remove()
    return {layer: residuals[layer] for layer in layer_list}


def run_with_residual_patch(
    model: GPT,
    seq: torch.Tensor,
    patches: Mapping[int, torch.Tensor],
    positions: str,
    lengths: Sequence[int] | torch.Tensor,
    device: str | torch.device,
) -> torch.Tensor:
    """Run ``model(seq[:, :-1])`` with residual patches at selected positions.

    ``patches`` maps a layer index to a tensor of shape ``(B, T, C)`` where
    ``T = seq.shape[1] - 1``. For each patched layer, a forward hook replaces
    the block output residual at the positions selected by ``positions`` and
    ``lengths`` (per-row sentence lengths ``L_i``):

    * ``"first"``: input positions ``[0, L_i)`` (first copy tokens).
    * ``"second"``: input positions ``[L_i - 1, 2 * L_i - 1)`` (query
      positions that predict the second copy tokens ``L_i .. 2 * L_i - 1``).
    * ``"all"``: all input positions ``[0, T)``.

    Returns the logits of shape ``(B, T, V)``. Hooks are always removed before
    returning.
    """
    device = torch.device(device)
    seq = _validate_seq(seq, device)
    if positions not in ("first", "second", "all"):
        raise ValueError(
            f"positions must be 'first', 'second', or 'all', got {positions!r}"
        )
    batch_size, full_len = seq.shape
    input_len = full_len - 1
    length_list = _coerce_lengths(lengths, batch_size)
    for i, length in enumerate(length_list):
        if length < 1:
            raise ValueError(f"lengths[{i}] must be >= 1, got {length}")
        if positions == "second":
            if 2 * length - 1 > input_len:
                raise ValueError(
                    f"lengths[{i}]={length} requires second-copy positions up "
                    f"to {2 * length - 1}, but input length is {input_len}"
                )
        elif length > input_len:
            raise ValueError(
                f"lengths[{i}]={length} exceeds input length {input_len}"
            )
    if not isinstance(patches, Mapping):
        raise ValueError("patches must be a mapping from layer index to tensor")
    n_embd = model.cfg.n_embd
    normalized: dict[int, torch.Tensor] = {}
    for layer, patch in patches.items():
        if isinstance(layer, bool) or not isinstance(layer, numbers.Integral):
            raise ValueError(f"patch layer must be an int, got {layer!r}")
        index = int(layer)
        if not 0 <= index < len(model.blocks):
            raise ValueError(
                f"patch layer {index} is out of range for model with "
                f"{len(model.blocks)} layers"
            )
        if not isinstance(patch, torch.Tensor):
            raise ValueError(
                f"patch for layer {index} must be a torch.Tensor, "
                f"got {type(patch).__name__}"
            )
        if patch.shape != (batch_size, input_len, n_embd):
            raise ValueError(
                f"patch for layer {index} must have shape "
                f"({batch_size}, {input_len}, {n_embd}), got {tuple(patch.shape)}"
            )
        normalized[index] = patch
    if not normalized:
        logits, _ = model(seq[:, :-1])
        return logits
    mask = _position_mask(length_list, input_len, positions, device)
    handles = []
    try:
        for layer, patch in normalized.items():
            def make_hook(patch_tensor: torch.Tensor):
                def hook(module, inputs, output):
                    source = patch_tensor.to(
                        device=output.device, dtype=output.dtype
                    )
                    mask_on_device = mask.to(device=output.device)
                    return torch.where(
                        mask_on_device.unsqueeze(-1), source, output
                    )

                return hook

            handles.append(
                model.blocks[layer].register_forward_hook(make_hook(patch))
            )
        logits, _ = model(seq[:, :-1])
    finally:
        for handle in handles:
            handle.remove()
    return logits


def run_patching_experiment(
    model: GPT,
    task: dict,
    device: str | torch.device,
    layers: Iterable[int] | None = None,
    batch_size: int = 64,
) -> dict:
    """Run clean/corrupt activation patching over ``layers`` for a copy task.

    ``task`` is the dict returned by ``tiny_llm.circuits.build_copy_task`` with
    keys ``clean``, ``corrupt``, ``lengths``, ``max_len``, and ``n_sentences``.
    ``clean`` and ``corrupt`` are integer tensors of shape ``(N, S)`` where
    each row holds ``[s, s]`` (clean) or ``[s2, s]`` (corrupt) padded to
    ``S >= 2 * max_len``; the model input is ``seq[:, :-1]`` of length
    ``T = S - 1``.

    Second-copy accuracy is the top-1 accuracy over tokens ``t`` in
    ``[L_i, 2 * L_i)`` predicted from logits at ``t - 1``, averaged over
    sentences (the same metric as ``tiny_llm.circuits.evaluate_copying``).
    For each layer, clean residuals are patched into the corrupt run at
    ``"first"`` and ``"second"`` positions (clean->corrupt recovery), and
    corrupt residuals are patched into the clean run at the same positions
    (corrupt->clean drop). Rows are processed in batches of ``batch_size``;
    when ``N <= batch_size`` all rows run at once.

    Returns a dict with ``clean_accuracy``, ``corrupt_accuracy``, ``layers``,
    ``first_copy``, ``second_copy``, ``corrupt_to_clean``, and
    ``n_sentences``.
    """
    device = torch.device(device)
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, numbers.Integral)
        or int(batch_size) < 1
    ):
        raise ValueError(
            f"batch_size must be an integer >= 1, got {batch_size!r}"
        )
    batch_size = int(batch_size)
    if not isinstance(task, Mapping):
        raise ValueError("task must be a mapping with copy-task keys")
    required = ("clean", "corrupt", "lengths", "max_len")
    missing = [key for key in required if key not in task]
    if missing:
        raise ValueError(
            f"task is missing required key(s): {', '.join(missing)}"
        )
    clean = _as_token_tensor(task["clean"], device, "clean")
    corrupt = _as_token_tensor(task["corrupt"], device, "corrupt")
    if clean.shape != corrupt.shape:
        raise ValueError(
            f"clean and corrupt must have the same shape, got "
            f"{tuple(clean.shape)} and {tuple(corrupt.shape)}"
        )
    n_sentences, full_len = clean.shape
    if n_sentences < 1:
        raise ValueError("task must contain at least one sentence")
    max_len = task["max_len"]
    if (
        isinstance(max_len, bool)
        or not isinstance(max_len, numbers.Integral)
        or int(max_len) < 1
    ):
        raise ValueError(
            f"max_len must be an integer >= 1, got {max_len!r}"
        )
    max_len = int(max_len)
    if full_len < 2 * max_len:
        raise ValueError(
            f"sequence length {full_len} is too short for max_len {max_len}; "
            f"expected at least {2 * max_len}"
        )
    lengths = _coerce_lengths(task["lengths"], n_sentences)
    for i, length in enumerate(lengths):
        if length < 1:
            raise ValueError(f"lengths[{i}] must be >= 1, got {length}")
        if length > max_len:
            raise ValueError(
                f"lengths[{i}]={length} exceeds max_len {max_len}"
            )
    if "n_sentences" in task:
        task_n = task["n_sentences"]
        if (
            isinstance(task_n, bool)
            or not isinstance(task_n, numbers.Integral)
            or int(task_n) != n_sentences
        ):
            raise ValueError(
                f"task n_sentences ({task_n!r}) does not match number of rows "
                f"({n_sentences})"
            )
    layer_list = _validate_layer_indices(model, layers)
    model.eval()
    clean_scores: list[float] = []
    corrupt_scores: list[float] = []
    c2c_first_scores: dict[int, list[float]] = {
        layer: [] for layer in layer_list
    }
    c2c_second_scores: dict[int, list[float]] = {
        layer: [] for layer in layer_list
    }
    cor2clean_first_scores: dict[int, list[float]] = {
        layer: [] for layer in layer_list
    }
    cor2clean_second_scores: dict[int, list[float]] = {
        layer: [] for layer in layer_list
    }
    with torch.no_grad():
        for start in range(0, n_sentences, batch_size):
            end = min(start + batch_size, n_sentences)
            batch_lengths = lengths[start:end]
            clean_batch = clean[start:end]
            corrupt_batch = corrupt[start:end]
            clean_logits, _ = model(clean_batch[:, :-1])
            corrupt_logits, _ = model(corrupt_batch[:, :-1])
            clean_scores.extend(
                _second_copy_accuracies(
                    clean_logits, clean_batch, batch_lengths
                )
            )
            corrupt_scores.extend(
                _second_copy_accuracies(
                    corrupt_logits, corrupt_batch, batch_lengths
                )
            )
            for layer in layer_list:
                clean_residuals = capture_residuals(
                    model, clean_batch, [layer], device
                )
                corrupt_residuals = capture_residuals(
                    model, corrupt_batch, [layer], device
                )
                patched = run_with_residual_patch(
                    model,
                    corrupt_batch,
                    clean_residuals,
                    "first",
                    batch_lengths,
                    device,
                )
                c2c_first_scores[layer].extend(
                    _second_copy_accuracies(
                        patched, clean_batch, batch_lengths
                    )
                )
                patched = run_with_residual_patch(
                    model,
                    corrupt_batch,
                    clean_residuals,
                    "second",
                    batch_lengths,
                    device,
                )
                c2c_second_scores[layer].extend(
                    _second_copy_accuracies(
                        patched, clean_batch, batch_lengths
                    )
                )
                patched = run_with_residual_patch(
                    model,
                    clean_batch,
                    corrupt_residuals,
                    "first",
                    batch_lengths,
                    device,
                )
                cor2clean_first_scores[layer].extend(
                    _second_copy_accuracies(
                        patched, clean_batch, batch_lengths
                    )
                )
                patched = run_with_residual_patch(
                    model,
                    clean_batch,
                    corrupt_residuals,
                    "second",
                    batch_lengths,
                    device,
                )
                cor2clean_second_scores[layer].extend(
                    _second_copy_accuracies(
                        patched, clean_batch, batch_lengths
                    )
                )
    clean_accuracy = sum(clean_scores) / n_sentences
    corrupt_accuracy = sum(corrupt_scores) / n_sentences
    denominator = clean_accuracy - corrupt_accuracy

    def recovery(accuracy: float) -> float:
        if denominator == 0.0:
            return 0.0
        return (accuracy - corrupt_accuracy) / denominator

    first_copy = []
    second_copy = []
    cor2clean_first = []
    cor2clean_second = []
    for layer in layer_list:
        acc_first = sum(c2c_first_scores[layer]) / n_sentences
        acc_second = sum(c2c_second_scores[layer]) / n_sentences
        first_copy.append(
            {
                "layer": layer,
                "accuracy": float(acc_first),
                "recovery": float(recovery(acc_first)),
            }
        )
        second_copy.append(
            {
                "layer": layer,
                "accuracy": float(acc_second),
                "recovery": float(recovery(acc_second)),
            }
        )
        acc_cor_first = sum(cor2clean_first_scores[layer]) / n_sentences
        acc_cor_second = sum(cor2clean_second_scores[layer]) / n_sentences
        cor2clean_first.append(
            {
                "layer": layer,
                "accuracy": float(acc_cor_first),
                "drop": float(clean_accuracy - acc_cor_first),
            }
        )
        cor2clean_second.append(
            {
                "layer": layer,
                "accuracy": float(acc_cor_second),
                "drop": float(clean_accuracy - acc_cor_second),
            }
        )
    return {
        "clean_accuracy": float(clean_accuracy),
        "corrupt_accuracy": float(corrupt_accuracy),
        "layers": list(layer_list),
        "first_copy": first_copy,
        "second_copy": second_copy,
        "corrupt_to_clean": {
            "first_copy": cor2clean_first,
            "second_copy": cor2clean_second,
        },
        "n_sentences": int(n_sentences),
    }
