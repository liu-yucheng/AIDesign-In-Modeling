"""Tests for weight-space program validation, operations, and guards."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pathlib

import pytest
import torch

from aid_in.libs.wsp import operations, program
from aid_in.libs.wsp.errors import ProgramGuardError, WeightProgramError


def _make_state() -> dict:
    """Create a small synthetic state dictionary for operation tests."""
    result = {
        "layer.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3),
        "layer.bias": torch.tensor([1.0, 2.0, 3.0]),
        "norm.weight": torch.tensor([2.0, 4.0]),
        "counter": torch.tensor([1, 2, 3], dtype=torch.int64),
    }
    return result


def _apply(operations_list: list, state: dict, context: dict, guards: dict | None = None) -> tuple[dict, dict]:
    """Apply a program operation list to a state dictionary."""
    program_dictionary = {"version": 1, "operations": operations_list}
    if guards is not None:
        program_dictionary["guards"] = guards
    program.verify_program(program_dictionary)
    base_state = {name: value.clone() for name, value in state.items()}
    return program.apply_program_to_state(state, base_state, program_dictionary, context)


def _context(tmp_path: pathlib.Path) -> dict:
    """Create a minimal program execution context."""
    return {"part_name": "denoiser", "program_directory": tmp_path, "source_cache": {}}


def test_operation_schema_lists_all_operations() -> None:
    """Tests that the schema exposes every operation and the example program verifies."""
    schema = operations.get_operation_schema()
    for operation_name in (
        "scale",
        "shift",
        "fill",
        "clamp",
        "add_noise",
        "normalize",
        "low_rank_add",
        "prune",
        "task_vector",
        "interpolate",
        "copy",
    ):
        assert operation_name in schema["operations"]
    assert "scale" in operations.format_operation_reference()
    program.verify_program(schema["example_program"])


def test_verify_program_rejects_invalid_operations_and_guards() -> None:
    """Tests that invalid operations, fields, patterns, and guards are rejected."""
    with pytest.raises(WeightProgramError):
        program.verify_program({"operations": []})
    with pytest.raises(WeightProgramError):
        program.verify_program({"operations": [{"op": "unknown", "params": ".*"}]})
    with pytest.raises(WeightProgramError):
        program.verify_program({"operations": [{"op": "scale", "params": ".*", "factor": 1.0, "extra": 1}]})
    with pytest.raises(WeightProgramError):
        program.verify_program({"operations": [{"op": "scale", "params": "[", "factor": 1.0}]})
    with pytest.raises(WeightProgramError):
        program.verify_program({"operations": [{"op": "scale", "params": ".*", "factor": 1.0}], "guards": {"x": 1}})
    with pytest.raises(WeightProgramError):
        program.verify_program(
            {"operations": [{"op": "scale", "params": ".*", "factor": 1.0}], "guards": {"max_changed_fraction": 2}}
        )
    with pytest.raises(WeightProgramError):
        program.verify_program({"operations": [{"op": "prune", "params": ".*", "fraction": 0.0}]})
    with pytest.raises(WeightProgramError):
        program.verify_program({"operations": [{"op": "low_rank_add", "params": ".*", "rank": 2, "left": [[1.0]]}]})


def test_scale_with_slice_and_non_floating_skip(tmp_path: pathlib.Path) -> None:
    """Tests sliced scaling and skipping of non-floating tensors."""
    state = _make_state()
    edited, report = _apply(
        [{"op": "scale", "params": ".*", "factor": 2.0, "slice": [0]}],
        state,
        _context(tmp_path),
    )
    assert torch.allclose(edited["layer.weight"][0], state["layer.weight"][0] * 2.0)
    assert torch.allclose(edited["layer.weight"][1], state["layer.weight"][1])
    assert torch.allclose(edited["layer.bias"], torch.tensor([2.0, 2.0, 3.0]))
    assert torch.allclose(edited["norm.weight"], torch.tensor([4.0, 4.0]))
    assert torch.equal(edited["counter"], state["counter"])
    operation_report = report["operations"][0]
    assert "counter" in operation_report["skipped_non_floating_names"]
    assert "layer.weight" in operation_report["edited_tensor_names"]
    assert report["change_summary"]["changed_element_count"] == 4


def test_shift_fill_and_clamp(tmp_path: pathlib.Path) -> None:
    """Tests scalar shifting, constant filling, and clamping."""
    state = _make_state()
    edited, _ = _apply(
        [
            {"op": "shift", "params": "^layer\\.bias$", "value": -2.0},
            {"op": "fill", "params": "^layer\\.bias$", "value": 5.0},
            {"op": "clamp", "params": "^layer\\.bias$", "minimum": 1.0, "maximum": 4.0},
        ],
        state,
        _context(tmp_path),
    )
    assert torch.allclose(edited["layer.bias"], torch.tensor([4.0, 4.0, 4.0]))

    edited_fill, _ = _apply([{"op": "fill", "params": "^layer\\.weight$"}], state, _context(tmp_path))
    assert torch.equal(edited_fill["layer.weight"], torch.zeros_like(state["layer.weight"]))


def test_add_noise_is_deterministic_and_seeded(tmp_path: pathlib.Path) -> None:
    """Tests deterministic seeded Gaussian noise addition."""
    state = _make_state()
    operation = {"op": "add_noise", "params": "^layer\\.weight$", "standard_deviation": 0.1, "seed": 7}
    first, _ = _apply([operation], state, _context(tmp_path))
    second, _ = _apply([operation], state, _context(tmp_path))
    third, _ = _apply([{**operation, "seed": 8}], state, _context(tmp_path))
    assert torch.equal(first["layer.weight"], second["layer.weight"])
    assert not torch.equal(first["layer.weight"], third["layer.weight"])
    difference = first["layer.weight"] - state["layer.weight"]
    assert 0.0 < difference.std().item() < 0.3


def test_low_rank_add_with_provided_matrices(tmp_path: pathlib.Path) -> None:
    """Tests explicit low-rank matrix addition and rank validation."""
    state = _make_state()
    edited, _ = _apply(
        [
            {
                "op": "low_rank_add",
                "params": "^layer\\.weight$",
                "left": [[1.0], [2.0]],
                "right": [[3.0, 0.0, -3.0]],
                "scale": 0.5,
            }
        ],
        state,
        _context(tmp_path),
    )
    expected_delta = 0.5 * torch.tensor([[1.0], [2.0]]) @ torch.tensor([[3.0, 0.0, -3.0]])
    assert torch.allclose(edited["layer.weight"], state["layer.weight"] + expected_delta)

    random_first, _ = _apply(
        [{"op": "low_rank_add", "params": "^layer\\.weight$", "rank": 2, "scale": 0.01, "seed": 3}],
        state,
        _context(tmp_path),
    )
    random_second, _ = _apply(
        [{"op": "low_rank_add", "params": "^layer\\.weight$", "rank": 2, "scale": 0.01, "seed": 3}],
        state,
        _context(tmp_path),
    )
    assert torch.equal(random_first["layer.weight"], random_second["layer.weight"])


def test_prune_unstructured_and_structured(tmp_path: pathlib.Path) -> None:
    """Tests unstructured magnitude pruning and structured row pruning."""
    state = _make_state()
    edited, _ = _apply(
        [{"op": "prune", "params": "^layer\\.weight$", "fraction": 0.25}],
        state,
        _context(tmp_path),
    )
    edited_flat = edited["layer.weight"].reshape(-1)
    assert int((edited_flat == 0).sum().item()) == 2
    assert edited_flat[0].item() == 0.0
    assert edited_flat[1].item() == 0.0

    stacked = torch.tensor([[1.0, 1.0], [5.0, 5.0], [3.0, 3.0]])
    structured_state = {"matrix": stacked}
    structured, _ = _apply(
        [{"op": "prune", "params": "^matrix$", "fraction": 0.4, "dimension": 0}],
        structured_state,
        _context(tmp_path),
    )
    assert torch.equal(structured["matrix"][0], torch.zeros(2))
    assert torch.equal(structured["matrix"][1], stacked[1])
    assert torch.equal(structured["matrix"][2], stacked[2])


def test_normalize_restores_tensor_and_row_norms(tmp_path: pathlib.Path) -> None:
    """Tests whole-tensor and row-wise norm restoration against the base state."""
    state = _make_state()
    edited, _ = _apply(
        [
            {"op": "scale", "params": "^layer\\.weight$", "factor": 4.0},
            {"op": "normalize", "params": "^layer\\.weight$", "mode": "l2"},
        ],
        state,
        _context(tmp_path),
    )
    assert torch.allclose(edited["layer.weight"], state["layer.weight"])

    scaled_row, _ = _apply(
        [
            {"op": "scale", "params": "^layer\\.weight$", "factor": 5.0, "slice": [0]},
            {"op": "normalize", "params": "^layer\\.weight$", "mode": "rows"},
        ],
        state,
        _context(tmp_path),
    )
    assert torch.allclose(
        torch.linalg.vector_norm(scaled_row["layer.weight"], dim=1),
        torch.linalg.vector_norm(state["layer.weight"], dim=1),
    )


def test_task_vector_interpolate_copy_and_missing_source(
    tmp_path: pathlib.Path,
) -> None:
    """Tests source-model task vectors, interpolation, and tensor copy operations."""
    state = _make_state()
    source_model = tmp_path / "source_model"
    source_model.mkdir()
    source_modelers = {"denoiser": {"state_name": "model_saves/denoiser_state_curr.pt.zip"}}
    (source_model / "modelers_config.json").write_text(
        '{"denoiser": {"state_name": "model_saves/denoiser_state_curr.pt.zip"}}',
        encoding="utf-8",
    )
    source_state = {
        "layer.weight": state["layer.weight"] + 2.0,
        "layer.bias": state["layer.bias"] + 4.0,
    }
    from aid_in.libs.wsp import model_state

    model_state.save_state_archive(source_state, source_model / source_modelers["denoiser"]["state_name"])

    edited, _ = _apply(
        [
            {"op": "task_vector", "params": "^layer\\.weight$", "source_model": "source_model", "factor": 0.5},
            {"op": "interpolate", "params": "^layer\\.bias$", "source_model": "source_model", "alpha": 0.25},
        ],
        state,
        _context(tmp_path),
    )
    assert torch.allclose(edited["layer.weight"], state["layer.weight"] + 1.0)
    assert torch.allclose(edited["layer.bias"], state["layer.bias"] + 1.0)

    negated, _ = _apply(
        [
            {
                "op": "task_vector",
                "params": "^layer\\.bias$",
                "source_model": "source_model",
                "factor": -1.0,
            }
        ],
        state,
        _context(tmp_path),
    )
    assert torch.allclose(negated["layer.bias"], state["layer.bias"] - 4.0)

    copied, _ = _apply(
        [
            {"op": "fill", "params": "^layer\\.weight$"},
            {"op": "copy", "params": "^layer\\.weight$", "source_params": "^layer\\.weight$"},
        ],
        state,
        _context(tmp_path),
    )
    assert torch.equal(copied["layer.weight"], state["layer.weight"])

    copied_from_source, _ = _apply(
        [
            {
                "op": "copy",
                "params": "^layer\\.weight$",
                "source_model": "source_model",
                "source_params": "^layer\\.weight$",
            }
        ],
        state,
        _context(tmp_path),
    )
    assert torch.equal(copied_from_source["layer.weight"], source_state["layer.weight"])

    with pytest.raises(WeightProgramError):
        _apply(
            [{"op": "task_vector", "params": "^norm\\.weight$", "source_model": "source_model", "factor": 1.0}],
            state,
            _context(tmp_path),
        )


def test_guards_and_empty_selector_behavior(tmp_path: pathlib.Path) -> None:
    """Tests preserve guards, change bounds, and empty selector handling."""
    state = _make_state()
    with pytest.raises(ProgramGuardError) as preserve_error:
        _apply(
            [{"op": "scale", "params": ".*", "factor": 2.0}],
            state,
            _context(tmp_path),
            guards={"preserve": ["^layer\\.bias$"]},
        )
    assert preserve_error.value.report is not None
    assert preserve_error.value.report["guards"]["preserve_passed"] is False

    with pytest.raises(ProgramGuardError):
        _apply(
            [{"op": "scale", "params": "^layer\\.bias$", "factor": 2.0}],
            state,
            _context(tmp_path),
            guards={"max_changed_fraction": 0.01},
        )

    edited, report = _apply(
        [{"op": "scale", "params": "^missing$", "factor": 2.0, "allow_empty": True}],
        state,
        _context(tmp_path),
    )
    assert edited["layer.weight"].equal(state["layer.weight"])
    assert report["change_summary"]["changed_tensor_count"] == 0

    with pytest.raises(WeightProgramError):
        _apply([{"op": "scale", "params": "^missing$", "factor": 2.0}], state, _context(tmp_path))
