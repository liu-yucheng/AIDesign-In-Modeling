"""Weight comparison helpers for weight-space programming."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import math
import pathlib
import typing

import torch

from aid_in.libs.wsp import model_state


def compare_state_dictionaries(
    base_state: dict,
    edited_state: dict,
    max_tensor_count: int = 20,
) -> dict:
    """Compare two state dictionaries and summarize the weight changes.

    Args:
        base_state (dict): Base state dictionary.
        edited_state (dict): Edited state dictionary.
        max_tensor_count (int): Maximum number of detailed per-tensor entries.

    Returns:
        dict: Comparison counts, norms, differences, and largest per-tensor changes.
    """
    base_tensor_names = {str(name) for name, value in base_state.items() if isinstance(value, torch.Tensor)}
    edited_tensor_names = {str(name) for name, value in edited_state.items() if isinstance(value, torch.Tensor)}
    added_names = sorted(edited_tensor_names - base_tensor_names)
    removed_names = sorted(base_tensor_names - edited_tensor_names)
    shared_names = sorted(base_tensor_names & edited_tensor_names)
    changed_names = []
    shape_mismatch_names = []
    changed_element_count = 0
    shared_element_count = 0
    base_squared_sum = 0.0
    delta_squared_sum = 0.0
    absolute_difference_sum = 0.0
    max_abs_difference = 0.0
    tensor_changes = []

    for name in shared_names:
        base_tensor = base_state[name]
        edited_tensor = edited_state[name]
        if tuple(base_tensor.shape) != tuple(edited_tensor.shape):
            shape_mismatch_names.append(name)
            continue

        element_count = int(base_tensor.numel())
        shared_element_count += element_count
        base_float = base_tensor.detach().float().reshape(-1)
        edited_float = edited_tensor.detach().float().reshape(-1)
        difference = edited_float - base_float
        base_squared_sum += float(torch.sum(base_float * base_float).item())
        tensor_delta_squared = float(torch.sum(difference * difference).item())
        delta_squared_sum += tensor_delta_squared
        absolute_difference_sum += float(torch.sum(torch.abs(difference)).item())
        tensor_max_difference = float(torch.max(torch.abs(difference)).item()) if element_count > 0 else 0.0
        max_abs_difference = max(max_abs_difference, tensor_max_difference)

        if not torch.equal(base_tensor, edited_tensor):
            changed_names.append(name)
            changed_element_count += int(torch.count_nonzero(difference).item())
            tensor_changes.append(
                {
                    "name": name,
                    "changed_element_count": int(torch.count_nonzero(difference).item()),
                    "element_count": element_count,
                    "delta_l2_norm": math.sqrt(max(0.0, tensor_delta_squared)),
                    "max_abs_difference": tensor_max_difference,
                }
            )
    # end for

    tensor_changes.sort(key=lambda item: (-float(item["delta_l2_norm"]), str(item["name"])))
    described_changes = tensor_changes[: max(0, int(max_tensor_count))]
    base_norm = math.sqrt(max(0.0, base_squared_sum))
    delta_norm = math.sqrt(max(0.0, delta_squared_sum))
    result = {
        "shared_tensor_count": len(shared_names),
        "added_tensor_names": added_names,
        "removed_tensor_names": removed_names,
        "shape_mismatch_names": shape_mismatch_names,
        "changed_tensor_count": len(changed_names),
        "changed_tensor_names": changed_names,
        "shared_element_count": shared_element_count,
        "changed_element_count": changed_element_count,
        "changed_fraction": float(changed_element_count) / float(max(1, shared_element_count)),
        "base_l2_norm": base_norm,
        "delta_l2_norm": delta_norm,
        "relative_change": delta_norm / max(base_norm, 1e-12),
        "mean_abs_difference": absolute_difference_sum / float(max(1, shared_element_count)),
        "max_abs_difference": max_abs_difference,
        "largest_tensor_changes": described_changes,
    }
    return result


def compare_models(
    base_model_folder: typing.Union[str, pathlib.Path],
    edited_model_folder: typing.Union[str, pathlib.Path],
    part_name: typing.Union[str, None] = None,
    weight_type: typing.Union[str, None] = None,
    max_tensor_count: int = 20,
) -> dict:
    """Compare the weights of two model folders.

    Args:
        base_model_folder (str | pathlib.Path): Base model folder path.
        edited_model_folder (str | pathlib.Path): Edited model folder path.
        part_name (str | None): Optional model part name.
        weight_type (str | None): Optional weight type name.
        max_tensor_count (int): Maximum number of detailed per-tensor entries.

    Returns:
        dict: Per-slot weight comparison report.
    """
    base_folder = pathlib.Path(str(base_model_folder)).resolve()
    edited_folder = pathlib.Path(str(edited_model_folder)).resolve()
    effective_weight_type = model_state.verify_weight_type(weight_type)
    base_part_name = model_state.select_part_name(base_folder, part_name)
    edited_part_name = model_state.select_part_name(edited_folder, part_name)
    base_part_state = model_state.load_model_part_state(base_folder, base_part_name)
    edited_part_state = model_state.load_model_part_state(edited_folder, edited_part_name)
    selected_slot_names = edited_part_state.get_slot_names(effective_weight_type)
    slot_reports = {}

    for slot_name in selected_slot_names:
        base_state = base_part_state.get_state(slot_name)
        edited_state = edited_part_state.get_state(slot_name)
        slot_reports[slot_name] = compare_state_dictionaries(base_state, edited_state, max_tensor_count)

    result = {
        "base_model_path": str(base_folder),
        "edited_model_path": str(edited_folder),
        "family": model_state.detect_model_family(edited_folder),
        "part_name": base_part_name,
        "weight_type": effective_weight_type,
        "slots": slot_reports,
    }
    return result


def condense_comparison(comparison: dict, max_tensor_count: int = 5) -> dict:
    """Condense a model comparison report for language model feedback.

    Args:
        comparison (dict): Comparison report from `compare_models`.
        max_tensor_count (int): Maximum number of largest tensor changes per slot.

    Returns:
        dict: Condensed comparison report.
    """
    condensed_slots = {}
    for slot_name, slot_report in comparison.get("slots", {}).items():
        condensed_slots[slot_name] = {
            "changed_tensor_count": slot_report.get("changed_tensor_count"),
            "changed_element_count": slot_report.get("changed_element_count"),
            "changed_fraction": slot_report.get("changed_fraction"),
            "delta_l2_norm": slot_report.get("delta_l2_norm"),
            "relative_change": slot_report.get("relative_change"),
            "max_abs_difference": slot_report.get("max_abs_difference"),
            "largest_tensor_changes": slot_report.get("largest_tensor_changes", [])[:max_tensor_count],
        }
    result = {
        "family": comparison.get("family"),
        "part_name": comparison.get("part_name"),
        "weight_type": comparison.get("weight_type"),
        "slots": condensed_slots,
    }
    return result
