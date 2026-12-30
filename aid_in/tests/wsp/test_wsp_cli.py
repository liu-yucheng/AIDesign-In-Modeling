"""Tests for the "aid-in wsp" commands."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import json
import os
import pathlib
import subprocess
import sys

from aid_in.tests.wsp.helpers import prepare_test_model


def _run_command(command: str, environment_extra: dict | None = None, timeout: float = 120.0) -> tuple[int, str, str]:
    """Run a shell command with the project virtual environment on the path.

    Args:
        command (str): Shell command.
        environment_extra (dict | None): Extra environment variable values.
        timeout (float): Timeout length in seconds.

    Returns:
        tuple[int, str, str]: Exit code, standard output, and standard error.
    """
    environment = dict(os.environ)
    script_directory = str(pathlib.Path(sys.executable).parent)
    environment["PATH"] = script_directory + os.pathsep + environment.get("PATH", "")
    if environment_extra is not None:
        environment.update(environment_extra)
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout,
        shell=True,
        encoding="utf-8",
        errors="replace",
        env=environment,
    )
    return completed.returncode, completed.stdout, completed.stderr


def test_wsp_help_info_and_schema_commands() -> None:
    """Tests the top-level wsp help, info, and schema commands."""
    exit_code, stdout, stderr = _run_command("aid-in wsp help")
    assert exit_code == 0, stderr
    assert "Usage: aid-in wsp <command> ..." in stdout
    assert "aid-in wsp apply" in stdout
    assert "aid-in wsp program" in stdout

    exit_code, stdout, stderr = _run_command("aid-in wsp info")
    assert exit_code == 0, stderr
    assert "weight-space programming package info" in stdout

    exit_code, stdout, stderr = _run_command("aid-in wsp schema")
    assert exit_code == 0, stderr
    schema = json.loads(stdout)
    assert "low_rank_add" in schema["operations"]
    assert "task_vector" in schema["operations"]
    assert "example_program" in schema

    exit_code, _, stderr = _run_command("aid-in wsp unknown")
    assert exit_code != 0
    assert "unknown command" in stderr


def test_wsp_cli_inspect_apply_diff_and_evaluate(tmp_path: pathlib.Path) -> None:
    """Tests the inspect, apply, diff, and evaluate commands on a prepared DDPM model."""
    source = prepare_test_model(tmp_path, "ddpm")
    inspect_output = tmp_path / "summary.json"
    exit_code, stdout, stderr = _run_command(
        f'aid-in wsp inspect "{source}" --weight-type model --max-tensors 3 --output "{inspect_output}"'
    )
    assert exit_code == 0, stderr
    assert json.loads(stdout)["output_file"] == str(inspect_output)
    summary = json.loads(inspect_output.read_text(encoding="utf-8"))
    assert summary["family"] == "ddpm"
    assert len(summary["tensors"]) == 3
    assert summary["omitted_tensor_count"] > 0

    exit_code, stdout, stderr = _run_command(f'aid-in wsp inspect "{source}" --max-tensors 2')
    assert exit_code == 0, stderr
    stdout_summary = json.loads(stdout)
    assert stdout_summary["family"] == "ddpm"
    assert len(stdout_summary["tensors"]) == 2

    program_path = tmp_path / "program.json"
    program_data = {
        "version": 1,
        "description": "CLI scale biases",
        "operations": [{"op": "scale", "params": r".*bias$", "factor": 1.25}],
        "guards": {"require_finite": True, "max_changed_fraction": 0.25},
    }
    program_path.write_text(json.dumps(program_data), encoding="utf-8")
    output = tmp_path / "edited"
    exit_code, stdout, stderr = _run_command(
        f'aid-in wsp apply "{source}" "{program_path}" "{output}" --weight-type model'
    )
    assert exit_code == 0, stderr
    apply_report = json.loads(stdout)
    assert apply_report["status"] == "applied"
    assert apply_report["family"] == "ddpm"
    assert pathlib.Path(apply_report["program_file_location"]).is_file()

    exit_code, _, stderr = _run_command(f'aid-in wsp apply "{source}" "{program_path}" "{output}"')
    assert exit_code != 0
    assert "already exists" in stderr

    exit_code, stdout, stderr = _run_command(f'aid-in wsp diff "{source}" "{output}" --max-tensors 3')
    assert exit_code == 0, stderr
    diff_report = json.loads(stdout)
    assert diff_report["slots"]["model"]["changed_tensor_count"] > 0
    assert diff_report["slots"]["model"]["delta_l2_norm"] > 0.0

    results_folder = tmp_path / "results"
    exit_code, stdout, stderr = _run_command(
        f'aid-in wsp evaluate "{source}" "{output}" --sample-count 1 --steps 1 --seed 0 '
        f'--device cpu --output "{results_folder}"'
    )
    assert exit_code == 0, stderr
    evaluation_report = json.loads(stdout)
    assert evaluation_report["edited_samples"]["finite"] is True
    assert pathlib.Path(evaluation_report["preview_files"]["comparison_samples"]).is_file()

    guard_program_path = tmp_path / "guard_program.json"
    guard_program = {
        "operations": [{"op": "scale", "params": r".*weight$", "factor": 2.0}],
        "guards": {"preserve": [r".*bias$"], "max_changed_fraction": 0.25},
    }
    guard_program_path.write_text(json.dumps(guard_program), encoding="utf-8")
    exit_code, _, stderr = _run_command(f'aid-in wsp apply "{source}" "{guard_program_path}" "{tmp_path / "guarded"}"')
    assert exit_code != 0
    error_payload = json.loads(stderr)
    assert error_payload["status"] == "error"
    assert "guard violation" in error_payload["error"]


def test_wsp_program_requires_language_model_key(tmp_path: pathlib.Path) -> None:
    """Tests that the wsp program command reports a missing API key clearly."""
    source = prepare_test_model(tmp_path, "ddpm")
    output = tmp_path / "agent_output"
    exit_code, _, stderr = _run_command(
        f'aid-in wsp program "{source}" "scale biases" "{output}"',
        environment_extra={"AID_IN_WSP_LLM_API_KEY": ""},
    )
    assert exit_code != 0
    assert "API key" in stderr
