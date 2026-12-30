"""Tests for weight-space model state loading, inspection, application, and evaluation."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pathlib

import pytest
import torch

from aid_in.libs.wsp import comparison, evaluation, inspection, model_state, program
from aid_in.libs.wsp.errors import ProgramGuardError
from aid_in.tests.wsp.helpers import prepare_test_model

_FAMILY_NAMES = ("gan", "ddpm", "dit", "fm")
"""Model family names covered by the tests."""


def test_detect_model_family_and_part_names() -> None:
    """Tests family detection, part selection, and missing configuration errors."""
    repository_path = pathlib.Path(__file__).resolve().parents[3]
    test_data_path = repository_path / "aid_in_default_configs" / "test_data"

    for family in _FAMILY_NAMES:
        folder = test_data_path / family / "test_model"
        assert model_state.detect_model_family(folder) == family
        if family == "gan":
            assert model_state.get_available_part_names(folder) == ["generator", "discriminator"]
            assert model_state.select_part_name(folder) == "generator"
            assert model_state.select_part_name(folder, "discriminator") == "discriminator"
        else:
            assert model_state.get_available_part_names(folder) == ["denoiser"]
            assert model_state.select_part_name(folder) == "denoiser"

    with pytest.raises(FileNotFoundError):
        model_state.detect_model_family(test_data_path / "missing")
    with pytest.raises(ValueError):
        model_state.select_part_name(test_data_path / "ddpm" / "test_model", "discriminator")


def test_inspect_summary_and_tensor_limit(tmp_path: pathlib.Path) -> None:
    """Tests model inspection statistics and tensor catalog limiting."""
    source = prepare_test_model(tmp_path, "ddpm")
    summary = inspection.build_model_summary(source)
    assert summary["family"] == "ddpm"
    assert summary["part_name"] == "denoiser"
    assert summary["tensor_count"] > 10
    assert len(summary["tensors"]) == summary["tensor_count"]
    assert summary["element_count"] == sum(entry["element_count"] for entry in summary["tensors"])
    names = {entry["name"] for entry in summary["tensors"]}
    assert "counter" not in names
    assert any(name.endswith("bias") for name in names)
    assert summary["architecture"]["image_resolution"] == 16

    limited = inspection.build_model_summary(source, max_tensor_count=5)
    assert len(limited["tensors"]) == 5
    assert limited["omitted_tensor_count"] == summary["tensor_count"] - 5
    assert len(limited["omitted_tensor_names"]) == limited["omitted_tensor_count"]
    catalog_text = inspection.format_tensor_catalog(limited)
    assert "omitted_tensor_names:" in catalog_text
    assert limited["tensors"][0]["name"] in catalog_text


def test_apply_program_saves_model_folder_and_enforces_paths(tmp_path: pathlib.Path) -> None:
    """Tests program application, saved metadata, overwrite behavior, and path guards."""
    source = prepare_test_model(tmp_path, "ddpm")
    base_part_state = model_state.load_model_part_state(source, "denoiser")
    bias_name = "_bottleneck_first._first_convolution._normalization.bias"
    base_bias = base_part_state.model_state[bias_name]
    assert torch.isfinite(base_bias).all()

    output = tmp_path / "edited"
    program_dictionary = {
        "version": 1,
        "description": "Scale every bias by 1.5",
        "operations": [{"op": "scale", "params": r".*bias$", "factor": 1.5}],
        "guards": {"require_finite": True, "max_changed_fraction": 0.25},
    }
    report = program.apply_program_to_model(source, program_dictionary, output)
    assert report["status"] == "applied"
    assert pathlib.Path(report["program_file_location"]).is_file()
    assert pathlib.Path(report["report_file_location"]).is_file()
    assert (output / "wsp_program.json").is_file()
    assert (output / "wsp_report.json").is_file()
    assert report["change_summary"]["changed_tensor_count"] > 0
    assert report["slots"]["model"]["guards"]["require_finite_passed"] is True

    edited_part_state = model_state.load_model_part_state(output, "denoiser")
    edited_bias = edited_part_state.model_state[bias_name]
    assert torch.allclose(edited_bias, base_bias * 1.5)
    source_after = model_state.load_model_part_state(source, "denoiser")
    assert torch.equal(source_after.model_state[bias_name], base_bias)

    with pytest.raises(FileExistsError):
        program.apply_program_to_model(source, program_dictionary, output)
    overwritten = program.apply_program_to_model(source, program_dictionary, output, overwrite=True)
    assert overwritten["status"] == "applied"
    with pytest.raises(ValueError):
        program.apply_program_to_model(source, program_dictionary, source)
    with pytest.raises(ValueError):
        program.apply_program_to_model(source, program_dictionary, source / "nested")


def test_guard_violation_carries_report(tmp_path: pathlib.Path) -> None:
    """Tests that a failed guard reports the partial result and writes no output folder."""
    source = prepare_test_model(tmp_path, "ddpm")
    output = tmp_path / "rejected"
    program_dictionary = {
        "operations": [{"op": "scale", "params": r".*weight$", "factor": 2.0}],
        "guards": {"preserve": [r".*bias$"], "max_changed_fraction": 0.5},
    }
    with pytest.raises(ProgramGuardError) as guard_error:
        program.apply_program_to_model(source, program_dictionary, output)
    assert guard_error.value.report is not None
    assert guard_error.value.report["failed_slot"] == "model"
    assert pathlib.Path(output).exists() is False


def test_fm_ema_wrapper_and_weight_type_selection(tmp_path: pathlib.Path) -> None:
    """Tests that FM wrapper state keeps raw and EMA slots and honors weight type selection."""
    source = prepare_test_model(tmp_path, "fm")
    base_part_state = model_state.load_model_part_state(source, "denoiser")
    assert base_part_state.ema_state is not None
    bias_name = "_decoder_blocks.0._cross_attention._output.bias"
    assert bias_name in base_part_state.model_state

    auto_output = tmp_path / "auto_edited"
    program_dictionary = {
        "operations": [{"op": "shift", "params": r".*bias$", "value": 0.01}],
    }
    report = program.apply_program_to_model(source, program_dictionary, auto_output)
    assert set(report["slots"].keys()) == {"model", "ema"}
    auto_state = model_state.load_model_part_state(auto_output, "denoiser")
    assert torch.allclose(auto_state.model_state[bias_name], base_part_state.model_state[bias_name] + 0.01)
    assert torch.allclose(auto_state.ema_state[bias_name], base_part_state.ema_state[bias_name] + 0.01)

    model_output = tmp_path / "model_edited"
    program.apply_program_to_model(source, program_dictionary, model_output, weight_type="model")
    model_state_after = model_state.load_model_part_state(model_output, "denoiser")
    assert torch.allclose(
        model_state_after.model_state[bias_name],
        base_part_state.model_state[bias_name] + 0.01,
    )
    assert torch.equal(model_state_after.ema_state[bias_name], base_part_state.ema_state[bias_name])

    ema_output = tmp_path / "ema_edited"
    program.apply_program_to_model(source, program_dictionary, ema_output, weight_type="ema")
    ema_state_after = model_state.load_model_part_state(ema_output, "denoiser")
    assert torch.equal(ema_state_after.model_state[bias_name], base_part_state.model_state[bias_name])
    assert torch.allclose(ema_state_after.ema_state[bias_name], base_part_state.ema_state[bias_name] + 0.01)


def test_weight_type_ema_rejects_raw_only_part(tmp_path: pathlib.Path) -> None:
    """Tests that selecting EMA weights on a raw-only DDPM state fails clearly."""
    source = prepare_test_model(tmp_path, "ddpm")
    with pytest.raises(ValueError):
        program.apply_program_to_model(
            source,
            {"operations": [{"op": "scale", "params": r".*bias$", "factor": 1.1}]},
            tmp_path / "output",
            weight_type="ema",
        )


def test_compare_models_reports_tensor_changes(tmp_path: pathlib.Path) -> None:
    """Tests weight comparison counts and largest tensor change entries."""
    source = prepare_test_model(tmp_path, "dit")
    output = tmp_path / "edited"
    program.apply_program_to_model(
        source,
        {"operations": [{"op": "scale", "params": r".*bias$", "factor": 2.0}]},
        output,
    )
    report = comparison.compare_models(source, output)
    slot_report = report["slots"]["model"]
    assert slot_report["changed_tensor_count"] > 0
    assert slot_report["changed_element_count"] > 0
    assert slot_report["delta_l2_norm"] > 0.0
    assert len(slot_report["largest_tensor_changes"]) > 0
    assert all(name.endswith("bias") for name in slot_report["changed_tensor_names"])

    identical = comparison.compare_models(source, source)
    assert identical["slots"]["model"]["changed_tensor_count"] == 0
    assert identical["slots"]["model"]["delta_l2_norm"] == pytest.approx(0.0)


@pytest.mark.parametrize("family", ["ddpm", "gan", "dit", "fm"])
def test_evaluate_models_generates_samples_for_each_family(
    tmp_path: pathlib.Path,
    family: str,
) -> None:
    """Tests fixed-noise evaluation and preview files for every model family."""
    source = prepare_test_model(tmp_path, family)
    part_name = "generator" if family == "gan" else "denoiser"
    output = tmp_path / "edited"
    program.apply_program_to_model(
        source,
        {"operations": [{"op": "shift", "params": r".*bias$", "value": 0.001}]},
        output,
        part_name=part_name,
    )
    results_folder = tmp_path / "results"
    report = evaluation.evaluate_models(
        source,
        output,
        part_name=part_name,
        sample_count=1,
        sampling_steps=1,
        seed=3,
        output_folder=results_folder,
        device_name="cpu",
    )
    assert report["family"] == family
    assert report["sample_count"] == 1
    assert report["sampling_steps"] == 1
    assert report["base_samples"]["finite"] is True
    assert report["edited_samples"]["finite"] is True
    assert "mean_abs_difference" in report["sample_difference"]
    assert pathlib.Path(report["preview_files"]["base_samples"]).is_file()
    assert pathlib.Path(report["preview_files"]["edited_samples"]).is_file()
    assert pathlib.Path(report["preview_files"]["comparison_samples"]).is_file()
    assert report["weight_comparison"]["part_name"] == part_name
    condensed = evaluation.condense_evaluation(report)
    assert condensed["family"] == family
    assert "slots" in condensed["weight_comparison"]
