"""Closed-loop language model agent for weight-space programming."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import copy
import pathlib
import tempfile
import typing

from aid_in.libs.wsp import defaults, evaluation, inspection, language_model, model_state, program
from aid_in.libs.wsp.errors import WeightProgramError


def _collect_parts_for_save(
    source_folder: pathlib.Path,
    edited_part_name: str,
    edited_part_state: model_state.ModelPartState,
) -> dict[str, model_state.ModelPartState]:
    """Collect all available model part states for saving an output folder.

    Args:
        source_folder (pathlib.Path): Source model folder path.
        edited_part_name (str): Edited model part name.
        edited_part_state (model_state.ModelPartState): Edited part state.

    Returns:
        dict[str, model_state.ModelPartState]: Mapping from part name to part state.
    """
    result: dict[str, model_state.ModelPartState] = {edited_part_name: edited_part_state}
    for other_part_name in model_state.get_available_part_names(source_folder):
        if other_part_name == edited_part_name:
            continue
        try:
            other_part_state = model_state.load_model_part_state(source_folder, other_part_name)
        except FileNotFoundError:
            continue
        result[other_part_name] = other_part_state
    return result


def _extract_program_from_reply(reply: typing.Any) -> tuple[dict, bool, str]:
    """Extract a program and control flags from a language model reply.

    Args:
        reply (typing.Any): Parsed language model reply.

    Returns:
        tuple[dict, bool, str]: Program dictionary, done flag, and analysis text.

    Raises:
        WeightProgramError: If the reply is not a JSON object.
    """
    if not isinstance(reply, dict):
        raise WeightProgramError("Language model reply must be a JSON object")

    done_flag = bool(reply.get("done", False))
    analysis = str(reply.get("analysis", ""))
    nested_program = reply.get("program")
    if isinstance(nested_program, dict) and "operations" not in reply:
        raw_program = nested_program
    else:
        raw_program = reply

    candidate_program = copy.deepcopy(raw_program)
    for extra_key in ("done", "analysis"):
        candidate_program.pop(extra_key, None)
    return candidate_program, done_flag, analysis


def _condense_history_entry(
    iteration_index: int,
    program_dictionary: typing.Union[dict, None],
    report: typing.Union[dict, None],
    evaluation_report: typing.Union[dict, None],
    error_text: typing.Union[str, None],
) -> dict:
    """Build a compact history entry for the next language model prompt.

    Args:
        iteration_index (int): Zero-based iteration index.
        program_dictionary (dict | None): Proposed program.
        report (dict | None): Application report.
        evaluation_report (dict | None): Evaluation report.
        error_text (str | None): Error message when the iteration failed.

    Returns:
        dict: Compact history entry.
    """
    entry: dict = {"iteration": int(iteration_index)}
    if program_dictionary is not None:
        entry["program_description"] = program_dictionary.get("description", "")
        entry["operation_count"] = len(program_dictionary.get("operations", []))
    if report is not None:
        entry["application_report"] = program.condense_report(report)
    if evaluation_report is not None:
        entry["evaluation"] = evaluation.condense_evaluation(evaluation_report)
    if error_text is not None:
        entry["error"] = str(error_text)
    return entry


def run_language_model_agent(
    model_folder: typing.Union[str, pathlib.Path],
    instruction: str,
    output_folder: typing.Union[str, pathlib.Path],
    part_name: typing.Union[str, None] = None,
    weight_type: typing.Union[str, None] = None,
    max_iterations: int = defaults.DEFAULT_MAX_ITERATION_COUNT,
    evaluate: bool = False,
    sample_count: int = 4,
    sampling_steps: typing.Union[int, None] = None,
    seed: int = 0,
    max_tensor_count: int = defaults.DEFAULT_MAX_TENSOR_COUNT,
    overwrite: bool = False,
    planner: typing.Any = None,
    device_name: typing.Union[str, None] = None,
) -> dict:
    """Run a closed-loop language model agent that programs model weights.

    Each iteration asks the planner for one weight-space program, validates and applies the program to the
    working weights, optionally evaluates generated samples, and feeds the result to the next iteration.

    Args:
        model_folder (str | pathlib.Path): Source model folder path.
        instruction (str): Natural-language editing instruction.
        output_folder (str | pathlib.Path): Output programmed model folder path.
        part_name (str | None): Optional model part name.
        weight_type (str | None): Optional weight type name.
        max_iterations (int): Maximum number of planner iterations.
        evaluate (bool): Whether to generate samples as feedback after each accepted edit.
        sample_count (int): Number of generated evaluation samples.
        sampling_steps (int | None): Optional sampling step count override.
        seed (int): Random seed for evaluation.
        max_tensor_count (int): Maximum number of detailed tensor entries in the model summary.
        overwrite (bool): Whether to replace an existing output model folder.
        planner (typing.Any): Optional planner object; defaults to `LanguageModelPlanner`.
        device_name (str | None): Evaluation device name, one of auto, cpu, or cuda.

    Returns:
        dict: Agent report with iterations, final program, application report, and evaluation.

    Raises:
        WeightProgramError: If the agent produces no accepted edit.
    """
    source_folder = pathlib.Path(str(model_folder)).resolve()
    family = model_state.detect_model_family(source_folder)
    effective_part_name = model_state.select_part_name(source_folder, part_name)
    effective_weight_type = model_state.verify_weight_type(weight_type)
    iteration_limit = max(1, int(max_iterations))
    summary = inspection.build_model_summary(
        source_folder,
        effective_part_name,
        effective_weight_type,
        max_tensor_count=max_tensor_count,
    )

    if planner is None:
        planner = language_model.LanguageModelPlanner()

    part_state_base = model_state.load_model_part_state(source_folder, effective_part_name)
    base_slot_states = part_state_base.clone_slot_states(effective_weight_type)
    working_slot_states = {slot: model_state.clone_state(state) for slot, state in base_slot_states.items()}
    accepted_any = False
    accepted_programs: list[dict] = []
    accepted_reports: list[dict] = []
    accepted_evaluations: list[dict] = []
    history: list[dict] = []
    last_error_text: typing.Union[str, None] = None
    feedback: dict = {}
    done_requested = False
    program_directory = pathlib.Path.cwd()

    with tempfile.TemporaryDirectory(prefix="aid_in_wsp_") as temporary_directory_name:
        temporary_directory = pathlib.Path(temporary_directory_name)

        for iteration_index in range(iteration_limit):
            feedback_for_prompt = feedback
            reply = planner.propose_program(
                instruction,
                summary,
                history=history,
                feedback=feedback_for_prompt,
            )
            program_dictionary: typing.Union[dict, None] = None

            try:
                program_dictionary, done_flag, analysis = _extract_program_from_reply(reply)
                if program_dictionary.get("part") is not None:
                    requested_part = model_state.select_part_name(source_folder, str(program_dictionary["part"]))
                    if requested_part != effective_part_name:
                        raise WeightProgramError(
                            f"Agent targets part {effective_part_name}; program requested part {requested_part}"
                        )
                program_dictionary["part"] = effective_part_name
                program_dictionary["weight_type"] = effective_weight_type
                operation_list = program_dictionary.get("operations")
                if not isinstance(operation_list, list) or len(operation_list) == 0:
                    if done_flag:
                        done_requested = True
                        history.append(_condense_history_entry(iteration_index, program_dictionary, None, None, None))
                        break
                    raise WeightProgramError("Program has no operations and done is not true")
                program.verify_program(program_dictionary)

                source_cache: dict = {}
                candidate_slot_states: dict[str, dict] = {}
                slot_reports: dict[str, dict] = {}

                for slot_name in working_slot_states:
                    slot_context = {
                        "part_name": effective_part_name,
                        "program_directory": program_directory,
                        "source_cache": source_cache,
                    }
                    edited_state, slot_report = program.apply_program_to_state(
                        working_slot_states[slot_name],
                        base_slot_states[slot_name],
                        program_dictionary,
                        slot_context,
                    )
                    candidate_slot_states[slot_name] = edited_state
                    slot_reports[slot_name] = slot_report

                application_report = {
                    "status": "applied",
                    "description": program_dictionary.get("description", ""),
                    "source_model_path": str(source_folder),
                    "family": family,
                    "part_name": effective_part_name,
                    "weight_type": effective_weight_type,
                    "slots": slot_reports,
                    "change_summary": program._aggregate_slot_reports(slot_reports),
                    "program": program_dictionary,
                }

                evaluation_report = None
                if evaluate:
                    candidate_part_state = copy.copy(part_state_base)
                    for slot_name, edited_state in candidate_slot_states.items():
                        candidate_part_state.set_state(slot_name, edited_state)
                    candidate_parts = _collect_parts_for_save(
                        source_folder,
                        effective_part_name,
                        candidate_part_state,
                    )
                    candidate_folder = temporary_directory / f"candidate_{iteration_index}"
                    model_state.save_model_folder(source_folder, candidate_folder, candidate_parts, overwrite=True)
                    evaluation_folder = temporary_directory / f"evaluation_{iteration_index}"
                    evaluation_report = evaluation.evaluate_models(
                        source_folder,
                        candidate_folder,
                        effective_part_name,
                        sample_count=sample_count,
                        sampling_steps=sampling_steps,
                        seed=seed,
                        output_folder=evaluation_folder,
                        device_name=device_name,
                    )
                    if not bool(evaluation_report["edited_samples"]["finite"]):
                        raise WeightProgramError("Edited model generated non-finite samples")

                working_slot_states = candidate_slot_states
                accepted_any = True
                accepted_programs.append(program_dictionary)
                accepted_reports.append(application_report)
                if evaluation_report is not None:
                    accepted_evaluations.append(evaluation_report)
                history.append(
                    _condense_history_entry(
                        iteration_index,
                        program_dictionary,
                        application_report,
                        evaluation_report,
                        None,
                    )
                )
                feedback = {
                    "status": "accepted",
                    "change_summary": application_report["change_summary"],
                    "application_report": program.condense_report(application_report),
                }
                if evaluation_report is not None:
                    feedback["evaluation"] = evaluation.condense_evaluation(evaluation_report)
                if analysis:
                    feedback["previous_analysis"] = analysis
                if done_flag:
                    done_requested = True
                    break
            except (WeightProgramError, ValueError, RuntimeError) as iteration_error:
                last_error_text = str(iteration_error)
                error_report = getattr(iteration_error, "report", None)
                history.append(
                    _condense_history_entry(
                        iteration_index,
                        program_dictionary,
                        error_report,
                        None,
                        last_error_text,
                    )
                )
                application_report = program.condense_report(error_report) if isinstance(error_report, dict) else None
                feedback = {
                    "status": "rejected",
                    "error": last_error_text,
                    "application_report": application_report,
                }
            # end try
        # end for

        if not accepted_any and not done_requested and last_error_text is not None:
            raise WeightProgramError(
                f"Weight-space programming agent produced no accepted edit: {last_error_text}",
                report={"iterations": history, "summary": summary},
            )

        if accepted_any:
            final_part_state = copy.copy(part_state_base)
            for slot_name, edited_state in working_slot_states.items():
                final_part_state.set_state(slot_name, edited_state)
            final_program = accepted_programs[-1]
            final_application_report = accepted_reports[-1]
            final_evaluation = accepted_evaluations[-1] if len(accepted_evaluations) > 0 else None
            status = "completed"
        else:
            final_part_state = copy.copy(part_state_base)
            final_program = None
            final_application_report = None
            final_evaluation = None
            status = "no_edits"

        final_parts = _collect_parts_for_save(source_folder, effective_part_name, final_part_state)
        saved_output = model_state.save_model_folder(source_folder, output_folder, final_parts, overwrite=overwrite)
        output_path = pathlib.Path(saved_output)
        programs_history_location = output_path / defaults.PROGRAMS_HISTORY_FILE_NAME
        program_location = output_path / defaults.PROGRAM_FILE_NAME
        report_location = output_path / defaults.REPORT_FILE_NAME
        program.save_json_file(accepted_programs, programs_history_location)

        if final_program is not None:
            program.save_json_file(final_program, program_location)

        if accepted_any and evaluate:
            final_evaluation = evaluation.evaluate_models(
                source_folder,
                output_path,
                effective_part_name,
                sample_count=sample_count,
                sampling_steps=sampling_steps,
                seed=seed,
                output_folder=output_path / defaults.RESULTS_FOLDER_NAME,
                device_name=device_name,
            )

        report = {
            "status": status,
            "instruction": str(instruction),
            "source_model_path": str(source_folder),
            "output_model_path": saved_output,
            "family": family,
            "part_name": effective_part_name,
            "weight_type": effective_weight_type,
            "max_iterations": iteration_limit,
            "evaluate": bool(evaluate),
            "sample_count": int(sample_count),
            "sampling_steps": sampling_steps,
            "seed": int(seed),
            "accepted_program_count": len(accepted_programs),
            "accepted_programs": accepted_programs,
            "iterations": history,
            "final_program": final_program,
            "final_application_report": final_application_report,
            "final_evaluation": final_evaluation,
            "program_file_location": str(program_location) if final_program is not None else None,
            "programs_history_file_location": str(programs_history_location),
            "report_file_location": str(report_location),
        }
        program.save_json_file(report, report_location)
        return report
