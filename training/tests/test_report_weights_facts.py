"""`training/scripts/report_checks/weights_facts.py`: the checkpoint reader that needs no torch,
and the numbers it derives, against a tiny model."""

import math

import numpy as np
import torch
import train_helpers as helpers

from tabsil.models import save_checkpoint


def _script():
    return helpers.load_script("scripts/report_checks/weights_facts.py", "report_weights_facts")


def _saved(tmp_path, dtype=None):
    model = helpers.tiny_model()
    borders = torch.linspace(-4, 4, 11)
    path = tmp_path / "final.pt"
    if dtype is None:
        save_checkpoint(path, model, borders)
    else:  # a training checkpoint: the weights under "model", here in another dtype
        state = {k: v.to(dtype) for k, v in model.state_dict().items()}
        torch.save({"model": state, "borders": borders, "step": 3}, path)
    return model, borders, path


def test_the_checkpoint_reader_matches_torch(tmp_path):
    script = _script()
    model, borders, path = _saved(tmp_path)
    state = script.load_torch_zip(str(path))
    assert state["model_type"] == "column_row_transformer"
    weights = state["state_dict"]
    reference = model.state_dict()
    assert list(weights) == list(reference)
    for name, value in reference.items():
        got = weights[name]
        assert got.shape == tuple(value.shape), name
        np.testing.assert_array_equal(got, value.double().numpy(), err_msg=name)
    np.testing.assert_array_equal(state["borders"], borders.double().numpy())


def test_the_checkpoint_reader_reads_bfloat16_training_checkpoints(tmp_path):
    script = _script()
    model, _, path = _saved(tmp_path, dtype=torch.bfloat16)
    state = script.load_torch_zip(str(path))
    assert state["step"] == 3
    for name, value in model.state_dict().items():
        want = value.to(torch.bfloat16).double().numpy()
        np.testing.assert_array_equal(state["model"][name], want, err_msg=name)


def test_facts_of_a_tiny_model(tmp_path):
    script = _script()
    model, borders, path = _saved(tmp_path)
    loaded = script.load_torch_zip(str(path))
    state = dict(loaded["state_dict"]) | {"borders": loaded["borders"]}
    counts = script.parameter_counts(state)
    assert {k: counts[k] for k in model.num_parameters_by_stage()} == (
        model.num_parameters_by_stage()
    )
    assert counts["total"] == model.num_parameters() and counts["not_a_stage"] == 0
    scales = script.head_scales(state)
    raw = scales.pop("raw")
    same = script.scale_changes(raw, raw)
    assert same["icl_layers"] == {
        "max_abs_difference": 0.0,
        "mean_abs_difference": 0.0,
        "mean_ratio": 1.0,
    }
    shifted = script.scale_changes(raw, {k: v + 0.5 for k, v in raw.items()})
    assert shifted["heads"]["max_abs_difference"] == 0.5
    cfg = model.config
    assert scales["groups"]["icl_layers"]["heads"] == cfg.nlayers * cfg.nhead
    first = next(r for r in scales["layers"] if r["group"] == "icl_layers" and r["layer"] == 0)
    want = model.icl_layers[0].attention.log_scale.head_scale.tolist()
    np.testing.assert_allclose(first["a"], want, atol=1e-4)
    later = next(r for r in scales["layers"] if r["group"] == "icl_layers" and r["layer"] == 1)
    assert "a" not in later and "mean" in later
    b = script.borders_facts(state["borders"])
    assert b["buckets"] == 10 and b["first"] == -4 and b["last"] == 4
    head = script.quantile_head(state)
    assert head["bias_sorted"] and abs(head["bias_at"]["0.5"]) < 1e-6


def test_the_target_encoder_chord_is_the_layer_norm_distance(tmp_path):
    # The report's claim: the LayerNorm of w y + b moves on a circle, so the distance between the
    # codes of two targets is the chord of the angle between them (in units of sqrt(width))
    script = _script()
    model, _, path = _saved(tmp_path)
    with torch.no_grad():  # a bias that is not zero, as after training
        model.icl_target["regression"].encode.bias.normal_()
    save_checkpoint(path, model, torch.linspace(-4, 4, 11))
    state = script.load_torch_zip(str(path))["state_dict"]
    facts = script.target_encoder(state, "icl_target", "icl_target_norm")
    encode = model.icl_target["regression"].encode
    width = encode.weight.shape[0]
    norm = torch.nn.LayerNorm(width, elementwise_affine=False, eps=0.0).double()

    def code(y: float) -> torch.Tensor:
        return norm(encode.weight.detach().double()[:, 0] * y + encode.bias.detach().double())

    for pair, chord in facts["chord"].items():
        y1, y2 = (float(v) for v in pair.split("->"))
        direct = float((code(y1) - code(y2)).norm()) / math.sqrt(width)
        assert abs(direct - chord) < 1e-4, (pair, direct, chord)
    # the resolution |d code / dy| / sqrt(width) is (1 / r) / (1 + ((y - y0) / r)^2)
    y0, r = facts["y0"], facts["r"]
    for y in (y0, y0 + r, y0 + 5 * r):
        eps = 1e-5 * r
        direct = float((code(y + eps) - code(y - eps)).norm()) / (2 * eps) / math.sqrt(width)
        assert abs(direct * r * (1 + ((y - y0) / r) ** 2) - 1) < 1e-4
