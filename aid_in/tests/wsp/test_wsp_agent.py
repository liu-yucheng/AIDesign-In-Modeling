"""Tests for the language model planner and closed-loop weight-space programming agent."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import json
import pathlib

import pytest
import torch

from aid_in.libs.wsp import agent, comparison, language_model, model_state
from aid_in.libs.wsp.errors import WeightProgramError
from aid_in.tests.wsp.helpers import prepare_test_model


class _SequencePlanner:
    """Test planner that returns a fixed sequence of replies."""

    def __init__(self, replies: list[dict]) -> None:
        """Initialize the planner with the replies to return.

        Args:
            replies (list[dict]): Reply dictionaries in call order.
        """
        self.replies = replies
        """Reply dictionaries in call order."""
        self.calls: list[dict] = []
        """Recorded call arguments."""

    def propose_program(
        self,
        instruction: str,
        model_summary: dict,
        history: list | None = None,
        feedback: dict | None = None,
    ) -> dict:
        """Return the next reply and record the prompt context.

        Args:
            instruction (str): Editing instruction.
            model_summary (dict): Model summary.
            history (list | None): Previous iteration entries.
            feedback (dict | None): Feedback from the previous iteration.

        Returns:
            dict: Reply dictionary.
        """
        self.calls.append(
            {
                "instruction": instruction,
                "model_summary": model_summary,
                "history": list(history or []),
                "feedback": dict(feedback or {}),
            }
        )
        reply_index = min(len(self.calls) - 1, len(self.replies) - 1)
        return self.replies[reply_index]


def test_extract_json_object_and_prompt_building() -> None:
    """Tests JSON extraction from prose or code fences and prompt content."""
    parsed = language_model.extract_json_object('Here is the plan:\n```json\n{"operations": []}\n```')
    assert parsed == {"operations": []}
    prose_parsed = language_model.extract_json_object('prefix {"done": true, "analysis": "none"} suffix')
    assert prose_parsed["done"] is True
    with pytest.raises(ValueError):
        language_model.extract_json_object("no json here")
    with pytest.raises(ValueError):
        language_model.extract_json_object("[1, 2, 3]")

    system_prompt = language_model.build_system_prompt()
    assert "low_rank_add" in system_prompt
    assert "task_vector" in system_prompt
    assert "Return only one JSON object" in system_prompt

    user_prompt = language_model.build_user_prompt(
        "Scale biases",
        {"family": "ddpm"},
        history=[{"iteration": 0}],
        feedback={"status": "accepted"},
    )
    user_data = json.loads(user_prompt)
    assert user_data["instruction"] == "Scale biases"
    assert user_data["model_summary"]["family"] == "ddpm"
    assert user_data["feedback"]["status"] == "accepted"


def test_load_language_model_configuration_from_environment() -> None:
    """Tests environment configuration defaults, validation, and timeout parsing."""
    with pytest.raises(ValueError):
        language_model.load_language_model_configuration({})

    configuration = language_model.load_language_model_configuration(
        {
            "AID_IN_WSP_LLM_API_KEY": " secret ",
            "AID_IN_WSP_LLM_BASE_URL": "http://localhost:8000/v1/",
            "AID_IN_WSP_LLM_MODEL": "local-model",
            "AID_IN_WSP_LLM_TIMEOUT_SECONDS": "30",
        }
    )
    assert configuration.api_key == "secret"
    assert configuration.base_url == "http://localhost:8000/v1"
    assert configuration.model_name == "local-model"
    assert configuration.timeout_seconds == pytest.approx(30.0)

    with pytest.raises(ValueError):
        language_model.load_language_model_configuration(
            {"AID_IN_WSP_LLM_API_KEY": "secret", "AID_IN_WSP_LLM_TIMEOUT_SECONDS": "bad"}
        )
    with pytest.raises(ValueError):
        language_model.load_language_model_configuration(
            {"AID_IN_WSP_LLM_API_KEY": "secret", "AID_IN_WSP_LLM_TIMEOUT_SECONDS": "0"}
        )


def test_injected_completion_function_planner() -> None:
    """Tests planner message construction and parsing with an injected completion function."""
    captured_messages = []

    def complete_function(messages: list[dict], configuration: language_model.LanguageModelConfiguration) -> str:
        """Return a JSON program reply and capture the request messages."""
        captured_messages.append(messages)
        assert configuration.api_key == "injected"
        return '```json\n{"analysis": "test", "operations": [{"op": "shift", "params": ".*bias$", "value": 0.1}]}\n```'

    planner = language_model.LanguageModelPlanner(complete_function=complete_function, temperature=0.2)
    reply = planner.propose_program("shift biases", {"family": "ddpm", "tensors": []})
    assert reply["operations"][0]["value"] == 0.1
    assert len(captured_messages) == 1
    assert captured_messages[0][0]["role"] == "system"
    assert captured_messages[0][1]["role"] == "user"


def test_agent_feeds_back_guard_failure_and_accepts_next_program(tmp_path: pathlib.Path) -> None:
    """Tests closed-loop feedback, evaluation, output metadata, and accepted history."""
    source = prepare_test_model(tmp_path, "ddpm")
    output = tmp_path / "agent_output"
    rejected_program = {
        "analysis": "too large",
        "operations": [{"op": "scale", "params": r".*bias$", "factor": 10.0}],
        "guards": {"max_changed_fraction": 0.00001},
    }
    accepted_program = {
        "analysis": "smaller edit",
        "operations": [{"op": "scale", "params": r".*bias$", "factor": 1.05}],
        "guards": {"require_finite": True},
        "done": True,
    }
    planner = _SequencePlanner([rejected_program, accepted_program])
    report = agent.run_language_model_agent(
        source,
        "scale all biases by a small amount",
        output,
        max_iterations=3,
        evaluate=True,
        sample_count=1,
        sampling_steps=1,
        seed=0,
        planner=planner,
        device_name="cpu",
    )
    assert report["status"] == "completed"
    assert report["accepted_program_count"] == 1
    assert len(report["iterations"]) == 2
    assert "guard violation" in report["iterations"][0]["error"]
    assert planner.calls[1]["feedback"]["status"] == "rejected"
    assert "error" in planner.calls[1]["feedback"]
    assert planner.calls[0]["model_summary"]["family"] == "ddpm"
    assert report["final_evaluation"]["edited_samples"]["finite"] is True
    comparison_file = report["final_evaluation"]["preview_files"]["comparison_samples"]
    assert pathlib.Path(comparison_file).is_file()

    assert (output / "wsp_program.json").is_file()
    assert (output / "wsp_programs.json").is_file()
    assert (output / "wsp_report.json").is_file()
    assert (output / "WSP-Results").is_dir()
    history = json.loads((output / "wsp_programs.json").read_text(encoding="utf-8"))
    assert len(history) == 1
    saved_report = json.loads((output / "wsp_report.json").read_text(encoding="utf-8"))
    assert saved_report["status"] == "completed"
    saved_program = json.loads((output / "wsp_program.json").read_text(encoding="utf-8"))
    assert saved_program.get("description", "") == ""


def test_agent_compounds_accepted_programs_without_evaluation(tmp_path: pathlib.Path) -> None:
    """Tests that accepted programs apply sequentially to the working weights."""
    source = prepare_test_model(tmp_path, "ddpm")
    output = tmp_path / "agent_output"
    bias_name = "_bottleneck_first._first_convolution._normalization.bias"
    base_state = model_state.load_model_part_state(source, "denoiser")
    base_bias = base_state.model_state[bias_name].clone()
    replies = [
        {"operations": [{"op": "scale", "params": r".*bias$", "factor": 1.1}]},
        {"operations": [{"op": "shift", "params": r".*bias$", "value": 0.25}], "done": True},
    ]
    planner = _SequencePlanner(replies)
    report = agent.run_language_model_agent(
        source,
        "compound edits",
        output,
        max_iterations=2,
        planner=planner,
        evaluate=False,
    )
    assert report["status"] == "completed"
    assert report["accepted_program_count"] == 2
    assert report["final_evaluation"] is None
    edited_state = model_state.load_model_part_state(output, "denoiser")
    assert torch.allclose(edited_state.model_state[bias_name], base_bias * 1.1 + 0.25)


def test_agent_done_reply_saves_unchanged_model(tmp_path: pathlib.Path) -> None:
    """Tests that a done reply without operations saves an unchanged output folder."""
    source = prepare_test_model(tmp_path, "ddpm")
    output = tmp_path / "agent_output"
    planner = _SequencePlanner([{"done": True, "analysis": "no edit needed", "operations": []}])
    report = agent.run_language_model_agent(source, "do nothing", output, planner=planner)
    assert report["status"] == "no_edits"
    assert report["accepted_program_count"] == 0
    assert report["final_program"] is None
    assert (output / "wsp_report.json").is_file()
    assert (output / "wsp_program.json").exists() is False
    weight_comparison = comparison.compare_models(source, output)
    assert weight_comparison["slots"]["model"]["changed_tensor_count"] == 0


def test_agent_fails_when_all_iterations_are_invalid(tmp_path: pathlib.Path) -> None:
    """Tests that repeated invalid programs raise after the iteration limit."""
    source = prepare_test_model(tmp_path, "ddpm")
    output = tmp_path / "agent_output"
    invalid_reply = {"operations": [{"op": "not_an_operation", "params": ".*"}]}
    planner = _SequencePlanner([invalid_reply])
    with pytest.raises(WeightProgramError) as agent_error:
        agent.run_language_model_agent(source, "invalid", output, max_iterations=2, planner=planner)
    assert agent_error.value.report is not None
    assert len(agent_error.value.report["iterations"]) == 2
    assert output.exists() is False
