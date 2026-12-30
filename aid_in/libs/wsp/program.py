"""Weight-space program validation, execution, guards, and model-level application."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import copy
import json
import math
import pathlib
import typing

import torch

from aid_in.libs.wsp import defaults, model_state, operations
from aid_in.libs.wsp.errors import ProgramGuardError, WeightProgramError

_GUARD_FIELDS = ("require_finite", "max_changed_fraction", "max_relative_change", "preserve")
"""Allowed guard field names."""


def verify_guards(guards: typing.Any) -> dict:
    """Verify a program guards dictionary.

    Args:
        guards (typing.Any): Guards value to verify.

    Returns:
        dict: Verified guards dictionary.

    Raises:
        WeightProgramError: If the guards are invalid.
    """
    if guards is None:
        result = {}
        return result

    if not isinstance(guards, dict):
        raise WeightProgramError('Field "guards" must be a JSON object')

    unknown_fields = sorted(set(guards.keys()) - set(_GUARD_FIELDS))
    if len(unknown_fields) > 0:
        unknown_text = ", ".join(str(name) for name in unknown_fields)
        raise WeightProgramError(f"Unknown guard fields: {unknown_text}")

    result = dict(guards)

    if "require_finite" in result and not isinstance(result["require_finite"], bool):
        raise WeightProgramError('Guard "require_finite" must be a boolean')

    if "max_changed_fraction" in result:
        value = result["max_changed_fraction"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise WeightProgramError('Guard "max_changed_fraction" must be a finite number')
        if float(value) < 0.0 or float(value) > 1.0:
            raise WeightProgramError('Guard "max_changed_fraction" must be in [0, 1]')

    if "max_relative_change" in result:
        value = result["max_relative_change"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise WeightProgramError('Guard "max_relative_change" must be a finite number')
        if float(value) < 0.0:
            raise WeightProgramError('Guard "max_relative_change" must be non-negative')

    if "preserve" in result:
        preserve_value = result["preserve"]
        if not isinstance(preserve_value, list):
            raise WeightProgramError('Guard "preserve" must be a list of regular expressions')
        for pattern in preserve_value:
            if not isinstance(pattern, str) or len(pattern) <= 0:
                raise WeightProgramError('Guard "preserve" items must be non-empty strings')
            operations.compile_parameter_pattern(pattern)

    return result


def verify_program(program: typing.Any) -> dict:
    """Verify a weight-space program dictionary.

    Args:
        program (typing.Any): Program dictionary to verify.

    Returns:
        dict: Verified program dictionary.

    Raises:
        WeightProgramError: If the program is invalid.
    """
    if not isinstance(program, dict):
        raise WeightProgramError("A weight-space program must be a JSON object")

    version = program.get("version", defaults.DEFAULT_PROGRAM_VERSION)
    if isinstance(version, bool) or not isinstance(version, int):
        raise WeightProgramError('Program field "version" must be an integer')
    if version not in defaults.SUPPORTED_PROGRAM_VERSIONS:
        supported_text = ", ".join(str(item) for item in defaults.SUPPORTED_PROGRAM_VERSIONS)
        raise WeightProgramError(f"Unsupported program version {version}; supported versions: {supported_text}")

    if "description" in program and program["description"] is not None:
        if not isinstance(program["description"], str):
            raise WeightProgramError('Program field "description" must be a string')

    if "part" in program and program["part"] is not None:
        if not isinstance(program["part"], str) or len(program["part"].strip()) <= 0:
            raise WeightProgramError('Program field "part" must be a non-empty string')

    if "weight_type" in program and program["weight_type"] is not None:
        model_state.verify_weight_type(program["weight_type"])

    operation_list = program.get("operations")
    if not isinstance(operation_list, list):
        raise WeightProgramError('Program field "operations" must be a list')
    if len(operation_list) == 0:
        raise WeightProgramError('Program field "operations" must contain at least one operation')

    for operation in operation_list:
        operations.verify_operation(operation)

    verify_guards(program.get("guards"))
    result = program
    return result


def load_program(source: typing.Union[str, pathlib.Path, dict]) -> dict:
    """Load a weight-space program from a dictionary, JSON file, or JSON text.

    Args:
        source (str | pathlib.Path | dict): Program source.

    Returns:
        dict: Loaded program dictionary.

    Raises:
        WeightProgramError: If the source cannot be parsed as a JSON object.
    """
    if isinstance(source, dict):
        result = copy.deepcopy(source)
    elif isinstance(source, pathlib.Path):
        text = source.read_text(encoding="utf-8")
        try:
            result = json.loads(text)
        except json.JSONDecodeError as decode_error:
            raise WeightProgramError(f"Program file is not valid JSON: {source}: {decode_error}") from decode_error
    else:
        text = str(source).strip()
        if len(text) > 0 and not text.startswith("{") and pathlib.Path(text).is_file():
            file_path = pathlib.Path(text)
            try:
                result = json.loads(file_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as decode_error:
                raise WeightProgramError(
                    f"Program file is not valid JSON: {file_path}: {decode_error}"
                ) from decode_error
        else:
            try:
                result = json.loads(text)
            except json.JSONDecodeError as decode_error:
                raise WeightProgramError(f"Program text is not valid JSON: {decode_error}") from decode_error

    if not isinstance(result, dict):
        raise WeightProgramError("A weight-space program must be a JSON object")
    return result


def save_json_file(content: typing.Any, location: typing.Union[str, pathlib.Path]) -> None:
    """Save a JSON-serializable object to a file with UTF-8 encoding.

    Args:
        content (typing.Any): JSON-serializable object.
        location (str | pathlib.Path): Target file location.
    """
    file_path = pathlib.Path(str(location))
    file_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False)
    file_path.write_text(text + "\n", encoding="utf-8")


def load_json_file(location: typing.Union[str, pathlib.Path]) -> typing.Any:
    """Load a JSON file with UTF-8 encoding.

    Args:
        location (str | pathlib.Path): Source file location.

    Returns:
        typing.Any: Loaded JSON content.
    """
    file_path = pathlib.Path(str(location))
    result = json.loads(file_path.read_text(encoding="utf-8"))
    return result


def _compute_change_summary(base_state: dict, working_state: dict) -> dict:
    """Compute tensor-level change statistics between two state dictionaries.

    Args:
        base_state (dict): Base state dictionary.
        working_state (dict): Working state dictionary.

    Returns:
        dict: Change summary with counts, norms, and changed tensor names.
    """
    changed_tensor_names = []
    changed_element_count = 0
    total_element_count = 0
    base_squared_sum = 0.0
    delta_squared_sum = 0.0
    max_abs_difference = 0.0

    for name, base_value in base_state.items():
        working_value = working_state.get(name)
        if not isinstance(base_value, torch.Tensor) or not isinstance(working_value, torch.Tensor):
            if base_value != working_value:
                changed_tensor_names.append(str(name))
            continue

        total_element_count += int(base_value.numel())
        base_float = base_value.detach().float().reshape(-1)
        working_float = working_value.detach().float().reshape(-1)
        base_squared_sum += float(torch.sum(base_float * base_float).item())

        if tuple(base_value.shape) != tuple(working_value.shape):
            changed_tensor_names.append(str(name))
            changed_element_count += int(max(base_value.numel(), working_value.numel()))
            delta_squared_sum += float(torch.sum((base_float - working_float[: base_float.numel()]) ** 2).item())
            max_abs_difference = float("inf")
            continue

        difference = working_float - base_float
        if not torch.equal(base_value, working_value):
            changed_tensor_names.append(str(name))
            changed_element_count += int(torch.count_nonzero(difference).item())
            max_abs_difference = max(max_abs_difference, float(torch.max(torch.abs(difference)).item()))
        delta_squared_sum += float(torch.sum(difference * difference).item())
    # end for

    base_norm = math.sqrt(max(0.0, base_squared_sum))
    delta_norm = math.sqrt(max(0.0, delta_squared_sum))
    changed_fraction = float(changed_element_count) / float(max(1, total_element_count))
    relative_change = delta_norm / max(base_norm, 1e-12)
    result = {
        "tensor_count": len(base_state),
        "total_element_count": total_element_count,
        "changed_tensor_count": len(changed_tensor_names),
        "changed_tensor_names": changed_tensor_names,
        "changed_element_count": changed_element_count,
        "changed_fraction": changed_fraction,
        "base_l2_norm": base_norm,
        "delta_l2_norm": delta_norm,
        "relative_change": relative_change,
        "max_abs_difference": max_abs_difference,
    }
    return result


def _evaluate_guards(
    program: dict,
    base_state: dict,
    working_state: dict,
    change_summary: dict,
) -> dict:
    """Evaluate program guards against a working state.

    Args:
        program (dict): Verified program dictionary.
        base_state (dict): Base state dictionary.
        working_state (dict): Working state dictionary.
        change_summary (dict): Change summary between the states.

    Returns:
        dict: Guard results and violation messages.
    """
    guards = verify_guards(program.get("guards"))
    require_finite = bool(guards.get("require_finite", True))
    violations = []
    finite_passed = True
    non_finite_names = []

    if require_finite:
        for name, value in working_state.items():
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                if not bool(torch.isfinite(value).all().item()):
                    finite_passed = False
                    non_finite_names.append(str(name))
        if not finite_passed:
            violations.append(f"Non-finite values in tensors: {', '.join(non_finite_names)}")

    max_changed_fraction = guards.get("max_changed_fraction")
    changed_fraction_passed = True
    if max_changed_fraction is not None:
        changed_fraction_passed = float(change_summary["changed_fraction"]) <= float(max_changed_fraction) + 1e-12
        if not changed_fraction_passed:
            violations.append(f"Changed fraction {change_summary['changed_fraction']} exceeds {max_changed_fraction}")

    max_relative_change = guards.get("max_relative_change")
    relative_change_passed = True
    if max_relative_change is not None:
        relative_change_passed = float(change_summary["relative_change"]) <= float(max_relative_change) + 1e-12
        if not relative_change_passed:
            violations.append(f"Relative change {change_summary['relative_change']} exceeds {max_relative_change}")

    preserve_patterns = guards.get("preserve", [])
    preserve_results = []
    preserve_passed = True
    for pattern in preserve_patterns:
        compiled = operations.compile_parameter_pattern(pattern)
        matched_names = sorted(str(name) for name in base_state if compiled.search(str(name)))
        if len(matched_names) == 0:
            preserve_passed = False
            violations.append(f'Preserve pattern "{pattern}" matched no tensor')
            preserve_results.append({"pattern": pattern, "matched_count": 0, "changed_names": []})
            continue
        changed_names = []
        for name in matched_names:
            base_value = base_state[name]
            working_value = working_state.get(name)
            if isinstance(base_value, torch.Tensor) and isinstance(working_value, torch.Tensor):
                if not torch.equal(base_value, working_value):
                    changed_names.append(name)
            elif base_value != working_value:
                changed_names.append(name)
        if len(changed_names) > 0:
            preserve_passed = False
            violations.append(f'Preserve pattern "{pattern}" changed tensors: {", ".join(changed_names)}')
        preserve_results.append(
            {"pattern": pattern, "matched_count": len(matched_names), "changed_names": changed_names}
        )

    result = {
        "require_finite": require_finite,
        "require_finite_passed": finite_passed,
        "max_changed_fraction": max_changed_fraction,
        "max_changed_fraction_passed": changed_fraction_passed,
        "max_relative_change": max_relative_change,
        "max_relative_change_passed": relative_change_passed,
        "preserve": preserve_results,
        "preserve_passed": preserve_passed,
        "violations": violations,
    }
    return result


def apply_program_to_state(
    state_dictionary: dict,
    base_state_dictionary: dict,
    program: dict,
    context: dict,
) -> tuple[dict, dict]:
    """Apply a verified weight-space program to one state dictionary.

    Args:
        state_dictionary (dict): Working state dictionary; it is not modified.
        base_state_dictionary (dict): Original base state dictionary of the same slot.
        program (dict): Verified weight-space program.
        context (dict): Execution context with part name and program directory.

    Returns:
        tuple[dict, dict]: Edited state dictionary and slot report.

    Raises:
        ProgramGuardError: If a guard fails; the error carries the slot report.
    """
    working_state = model_state.clone_state(state_dictionary)
    base_state = base_state_dictionary
    operation_reports = []

    for operation_index, operation in enumerate(program["operations"]):
        operation_context = dict(context)
        operation_context["operation_index"] = operation_index
        operation_context.setdefault("source_cache", {})
        floating_names, skipped_names = operations.find_matching_names(working_state, str(operation["params"]))
        allow_empty = bool(operation.get("allow_empty", False))

        if len(floating_names) == 0 and not allow_empty:
            raise WeightProgramError(
                f'Operation {operation_index} "{operation["op"]}" selector matched no editable floating tensor'
            )

        before_tensors = {
            name: working_state[name].detach().clone() for name in floating_names if name in working_state
        }
        notes = operations.apply_operation(
            operation,
            working_state,
            base_state,
            operation_context,
            matching_names=floating_names,
        )

        changed_names = []
        changed_elements = 0
        operation_delta_squared = 0.0
        operation_max_difference = 0.0

        for name, before_tensor in before_tensors.items():
            after_tensor = working_state.get(name)
            if not isinstance(after_tensor, torch.Tensor) or tuple(before_tensor.shape) != tuple(after_tensor.shape):
                changed_names.append(name)
                operation_delta_squared += float("inf")
                operation_max_difference = float("inf")
                continue
            if not torch.equal(before_tensor, after_tensor):
                changed_names.append(name)
                difference = after_tensor.detach().float() - before_tensor.detach().float()
                changed_elements += int(torch.count_nonzero(difference).item())
                operation_delta_squared += float(torch.sum(difference * difference).item())
                operation_max_difference = max(
                    operation_max_difference,
                    float(torch.max(torch.abs(difference)).item()),
                )
        # end for

        operation_report = {
            "index": operation_index,
            "operation": operation["op"],
            "matched_names": floating_names,
            "edited_tensor_names": changed_names,
            "changed_element_count": changed_elements,
            "delta_l2_norm": math.sqrt(max(0.0, operation_delta_squared)),
            "max_abs_difference": operation_max_difference,
            "skipped_non_floating_names": skipped_names,
        }
        for note_name in ("missing_source_names", "shape_mismatch_names", "skipped_incompatible_names"):
            if note_name in notes and len(notes[note_name]) > 0:
                operation_report[note_name] = notes[note_name]
        operation_reports.append(operation_report)
    # end for

    change_summary = _compute_change_summary(base_state, working_state)
    guard_results = _evaluate_guards(program, base_state, working_state, change_summary)
    slot_report = {
        "operations": operation_reports,
        "change_summary": change_summary,
        "guards": guard_results,
    }

    if len(guard_results["violations"]) > 0:
        message = "Weight-space program guard violation: " + "; ".join(guard_results["violations"])
        raise ProgramGuardError(message, report=slot_report)

    result_state = working_state
    return result_state, slot_report


def _aggregate_slot_reports(slot_reports: dict[str, dict]) -> dict:
    """Aggregate change summaries from multiple weight slot reports.

    Args:
        slot_reports (dict[str, dict]): Mapping from slot name to slot report.

    Returns:
        dict: Aggregated change summary.
    """
    total_element_count = 0
    changed_element_count = 0
    changed_tensor_count = 0
    base_squared_sum = 0.0
    delta_squared_sum = 0.0
    max_abs_difference = 0.0
    changed_names: set[str] = set()

    for slot_report in slot_reports.values():
        summary = slot_report["change_summary"]
        total_element_count += int(summary["total_element_count"])
        changed_element_count += int(summary["changed_element_count"])
        changed_tensor_count += int(summary["changed_tensor_count"])
        base_squared_sum += float(summary["base_l2_norm"]) ** 2
        delta_squared_sum += float(summary["delta_l2_norm"]) ** 2
        max_abs_difference = max(max_abs_difference, float(summary["max_abs_difference"]))
        changed_names.update(summary["changed_tensor_names"])

    base_norm = math.sqrt(max(0.0, base_squared_sum))
    delta_norm = math.sqrt(max(0.0, delta_squared_sum))
    result = {
        "slot_count": len(slot_reports),
        "total_element_count": total_element_count,
        "changed_element_count": changed_element_count,
        "changed_tensor_count": changed_tensor_count,
        "changed_tensor_names": sorted(changed_names),
        "changed_fraction": float(changed_element_count) / float(max(1, total_element_count)),
        "base_l2_norm": base_norm,
        "delta_l2_norm": delta_norm,
        "relative_change": delta_norm / max(base_norm, 1e-12),
        "max_abs_difference": max_abs_difference,
    }
    return result


def apply_program_to_model(
    model_folder: typing.Union[str, pathlib.Path],
    program: typing.Union[str, pathlib.Path, dict],
    output_folder: typing.Union[str, pathlib.Path],
    part_name: typing.Union[str, None] = None,
    weight_type: typing.Union[str, None] = None,
    overwrite: bool = False,
    program_directory: typing.Union[str, pathlib.Path, None] = None,
) -> dict:
    """Apply a weight-space program to a model folder and save a programmed model folder.

    Args:
        model_folder (str | pathlib.Path): Source model folder path.
        program (str | pathlib.Path | dict): Weight-space program source.
        output_folder (str | pathlib.Path): Output model folder path.
        part_name (str | None): Optional model part override.
        weight_type (str | None): Optional weight type override.
        overwrite (bool): Whether to replace an existing output model folder.
        program_directory (str | pathlib.Path | None): Base directory for relative source paths.

    Returns:
        dict: Application report.

    Raises:
        ProgramGuardError: If a guard fails; the error carries a partial report.
    """
    source_folder = pathlib.Path(str(model_folder)).resolve()
    family = model_state.detect_model_family(source_folder)
    loaded_program = load_program(program)
    verify_program(loaded_program)
    effective_program = copy.deepcopy(loaded_program)
    effective_part = model_state.select_part_name(
        source_folder,
        part_name if part_name is not None else loaded_program.get("part"),
    )
    effective_weight_type = model_state.verify_weight_type(
        weight_type if weight_type is not None else loaded_program.get("weight_type")
    )
    effective_program["part"] = effective_part
    effective_program["weight_type"] = effective_weight_type

    part_state = model_state.load_model_part_state(source_folder, effective_part)
    base_slot_states = part_state.clone_slot_states(effective_weight_type)
    working_slot_states = {slot: model_state.clone_state(state) for slot, state in base_slot_states.items()}
    source_cache: dict = {}
    slot_reports: dict[str, dict] = {}
    base_directory = program_directory if program_directory is not None else pathlib.Path.cwd()

    for slot_name in working_slot_states:
        slot_context = {
            "part_name": effective_part,
            "program_directory": base_directory,
            "source_cache": source_cache,
        }
        try:
            edited_state, slot_report = apply_program_to_state(
                working_slot_states[slot_name],
                base_slot_states[slot_name],
                effective_program,
                slot_context,
            )
        except ProgramGuardError as guard_error:
            partial_reports = dict(slot_reports)
            if guard_error.report is not None:
                partial_reports[slot_name] = guard_error.report
            partial_report = {
                "source_model_path": str(source_folder),
                "output_model_path": None,
                "family": family,
                "part_name": effective_part,
                "weight_type": effective_weight_type,
                "failed_slot": slot_name,
                "slots": partial_reports,
                "program": effective_program,
            }
            raise ProgramGuardError(str(guard_error), report=partial_report) from guard_error
        working_slot_states[slot_name] = edited_state
        slot_reports[slot_name] = slot_report
    # end for

    for slot_name, edited_state in working_slot_states.items():
        part_state.set_state(slot_name, edited_state)

    parts_to_write: dict[str, model_state.ModelPartState] = {effective_part: part_state}
    for other_part_name in model_state.get_available_part_names(source_folder):
        if other_part_name == effective_part:
            continue
        try:
            other_part_state = model_state.load_model_part_state(source_folder, other_part_name)
        except FileNotFoundError:
            continue
        parts_to_write[other_part_name] = other_part_state

    saved_output = model_state.save_model_folder(source_folder, output_folder, parts_to_write, overwrite=overwrite)
    report = {
        "status": "applied",
        "program_version": int(effective_program.get("version", defaults.DEFAULT_PROGRAM_VERSION)),
        "description": effective_program.get("description", ""),
        "source_model_path": str(source_folder),
        "output_model_path": saved_output,
        "family": family,
        "part_name": effective_part,
        "weight_type": effective_weight_type,
        "slots": slot_reports,
        "change_summary": _aggregate_slot_reports(slot_reports),
        "program": effective_program,
        "program_file_location": str(pathlib.Path(saved_output) / defaults.PROGRAM_FILE_NAME),
        "report_file_location": str(pathlib.Path(saved_output) / defaults.REPORT_FILE_NAME),
    }
    save_json_file(effective_program, report["program_file_location"])
    save_json_file(report, report["report_file_location"])
    return report


def condense_report(report: dict) -> dict:
    """Condense an application report for language model feedback.

    Args:
        report (dict): Full application report.

    Returns:
        dict: Condensed report with operation summaries and change statistics.
    """
    condensed_slots = {}
    for slot_name, slot_report in report.get("slots", {}).items():
        condensed_operations = []
        for operation_report in slot_report.get("operations", []):
            condensed_operations.append(
                {
                    "index": operation_report.get("index"),
                    "operation": operation_report.get("operation"),
                    "matched_count": len(operation_report.get("matched_names", [])),
                    "matched_names": operation_report.get("matched_names", [])[:20],
                    "edited_tensor_count": len(operation_report.get("edited_tensor_names", [])),
                    "changed_element_count": operation_report.get("changed_element_count"),
                    "delta_l2_norm": operation_report.get("delta_l2_norm"),
                    "max_abs_difference": operation_report.get("max_abs_difference"),
                }
            )
        condensed_slots[slot_name] = {
            "operations": condensed_operations,
            "change_summary": slot_report.get("change_summary"),
            "guards": slot_report.get("guards"),
        }
    result = {
        "status": report.get("status"),
        "family": report.get("family"),
        "part_name": report.get("part_name"),
        "weight_type": report.get("weight_type"),
        "slots": condensed_slots,
        "change_summary": report.get("change_summary"),
    }
    return result
