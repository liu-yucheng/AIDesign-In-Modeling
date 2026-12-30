"""Weight and architecture inspection helpers for weight-space programming."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import math
import pathlib
import typing

import torch

from aid_in.libs.wsp import defaults, model_state

_ARCHITECTURE_KEYS: dict[str, tuple[str, ...]] = {
    defaults.DDPM_FAMILY: (
        "image_resolution",
        "image_channel_count",
        "feature_map_count",
        "timestep_count",
        "beta_schedule",
        "channel_multipliers",
        "time_embedding_feature_count",
    ),
    defaults.DIT_FAMILY: (
        "image_resolution",
        "image_channel_count",
        "patch_size",
        "hidden_size",
        "encoder_depth",
        "decoder_depth",
        "head_count",
        "mlp_ratio",
        "time_embedding_feature_count",
        "sigma_min",
        "sigma_max",
        "sigma_data",
    ),
    defaults.FM_FAMILY: (
        "image_resolution",
        "image_channel_count",
        "patch_size",
        "hidden_size",
        "encoder_depth",
        "decoder_depth",
        "head_count",
        "mlp_ratio",
        "time_embedding_feature_count",
        "time_sampling",
        "logit_mean",
        "logit_std",
        "time_shift",
        "solver",
        "time_profile",
        "ema_decay",
    ),
    defaults.GAN_FAMILY: (
        "image_resolution",
        "image_channel_count",
        "label_resolution",
        "label_channel_count",
        "noise_resolution",
        "noise_channel_count",
        "feature_map_count",
    ),
}
"""Architecture configuration keys to include in a model summary for each family."""


def _json_number(value: typing.Any) -> typing.Union[float, None]:
    """Convert a numeric value into a finite JSON number or None.

    Args:
        value (typing.Any): Numeric value.

    Returns:
        float | None: Finite float value or None when the value is not finite.
    """
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        result = None
    else:
        if math.isfinite(numeric_value):
            result = numeric_value
        else:
            result = None
    return result


def summarize_tensor(tensor: torch.Tensor) -> dict:
    """Compute compact statistics of one tensor.

    Args:
        tensor (torch.Tensor): Tensor to summarize.

    Returns:
        dict: Shape, dtype, element count, and value statistics.
    """
    element_count = int(tensor.numel())
    finite = bool(torch.isfinite(tensor).all().item()) if tensor.is_floating_point() else True
    result = {
        "shape": [int(size) for size in tensor.shape],
        "dtype": str(tensor.dtype).replace("torch.", ""),
        "element_count": element_count,
        "finite": finite,
        "mean": None,
        "standard_deviation": None,
        "absolute_max": None,
        "l2_norm": None,
        "zero_fraction": None,
    }

    if element_count > 0:
        float_tensor = tensor.detach().float()
        result["mean"] = _json_number(torch.mean(float_tensor).item())
        if element_count > 1:
            result["standard_deviation"] = _json_number(torch.std(float_tensor, unbiased=False).item())
        else:
            result["standard_deviation"] = 0.0
        result["absolute_max"] = _json_number(torch.max(torch.abs(float_tensor)).item())
        result["l2_norm"] = _json_number(torch.linalg.vector_norm(float_tensor).item())
        result["zero_fraction"] = _json_number(torch.mean((float_tensor == 0).float()).item())

    return result


def _ema_difference_summary(model_state_dictionary: dict, ema_state_dictionary: dict) -> dict:
    """Summarize the difference between raw and EMA state dictionaries.

    Args:
        model_state_dictionary (dict): Raw state dictionary.
        ema_state_dictionary (dict): EMA state dictionary.

    Returns:
        dict: Difference summary.
    """
    shared_names = sorted(set(model_state_dictionary) & set(ema_state_dictionary))
    changed_names = []
    total_elements = 0
    changed_elements = 0
    max_abs_difference = 0.0
    squared_difference_sum = 0.0
    squared_model_sum = 0.0

    for name in shared_names:
        model_value = model_state_dictionary[name]
        ema_value = ema_state_dictionary[name]
        if not isinstance(model_value, torch.Tensor) or not isinstance(ema_value, torch.Tensor):
            continue
        if tuple(model_value.shape) != tuple(ema_value.shape):
            continue
        total_elements += int(model_value.numel())
        model_float = model_value.detach().float().reshape(-1)
        ema_float = ema_value.detach().float().reshape(-1)
        difference = ema_float - model_float
        if not torch.equal(model_value, ema_value):
            changed_names.append(name)
            changed_elements += int(torch.count_nonzero(difference).item())
            max_abs_difference = max(max_abs_difference, float(torch.max(torch.abs(difference)).item()))
        squared_difference_sum += float(torch.sum(difference * difference).item())
        squared_model_sum += float(torch.sum(model_float * model_float).item())

    delta_norm = math.sqrt(max(0.0, squared_difference_sum))
    model_norm = math.sqrt(max(0.0, squared_model_sum))
    result = {
        "changed_tensor_count": len(changed_names),
        "changed_element_count": changed_elements,
        "changed_fraction": float(changed_elements) / float(max(1, total_elements)),
        "delta_l2_norm": delta_norm,
        "relative_change": delta_norm / max(model_norm, 1e-12),
        "max_abs_difference": max_abs_difference,
    }
    return result


def _architecture_summary(family: str, section_configuration: dict) -> dict:
    """Extract architecture settings of a model part for a summary.

    Args:
        family (str): Model family name.
        section_configuration (dict): Modelers configuration section.

    Returns:
        dict: Selected architecture settings.
    """
    keys = _ARCHITECTURE_KEYS.get(family, ())
    result = {}
    for key in keys:
        if key in section_configuration:
            result[key] = section_configuration[key]
    return result


def _generation_defaults(model_folder: pathlib.Path) -> typing.Union[dict, None]:
    """Extract generation defaults from the coordinators configuration when present.

    Args:
        model_folder (pathlib.Path): Model folder path.

    Returns:
        dict | None: Selected generation settings, or None when absent.
    """
    configuration = model_state.load_coordinators_configuration(model_folder)
    if not isinstance(configuration, dict):
        return None
    generation_configuration = configuration.get("generation")
    if not isinstance(generation_configuration, dict):
        return None
    result = {}
    for key in ("image_count", "images_per_batch", "sampling_timestep_count"):
        if key in generation_configuration:
            result[key] = generation_configuration[key]
    return result


def build_model_summary(
    model_folder: typing.Union[str, pathlib.Path],
    part_name: typing.Union[str, None] = None,
    weight_type: typing.Union[str, None] = None,
    max_tensor_count: typing.Union[int, None] = None,
) -> dict:
    """Build a JSON-serializable summary of a model folder for reading and planning.

    Args:
        model_folder (str | pathlib.Path): Model folder path.
        part_name (str | None): Optional model part name.
        weight_type (str | None): Optional weight type name for tensor statistics.
        max_tensor_count (int | None): Optional maximum number of detailed tensor entries.

    Returns:
        dict: Model architecture, tensor catalog, and state summary.

    Raises:
        ValueError: If the model part or weight type is invalid.
    """
    folder_path = pathlib.Path(str(model_folder)).resolve()
    family = model_state.detect_model_family(folder_path)
    requested_weight_type = model_state.verify_weight_type(weight_type)
    effective_part_name = model_state.select_part_name(folder_path, part_name)
    part_state = model_state.load_model_part_state(folder_path, effective_part_name)
    available_slot_names = [defaults.WEIGHT_TYPE_MODEL]
    if part_state.ema_state is not None:
        available_slot_names.append(defaults.WEIGHT_TYPE_EMA)
    if requested_weight_type == defaults.WEIGHT_TYPE_EMA:
        statistics_slot_name = defaults.WEIGHT_TYPE_EMA
    else:
        statistics_slot_name = defaults.WEIGHT_TYPE_MODEL
    statistics_state = part_state.get_state(statistics_slot_name)
    tensor_entries = []
    for tensor_name in sorted(statistics_state.keys()):
        tensor_value = statistics_state[tensor_name]
        if isinstance(tensor_value, torch.Tensor):
            entry = {"name": str(tensor_name)}
            entry.update(summarize_tensor(tensor_value))
            tensor_entries.append(entry)
        else:
            tensor_entries.append(
                {
                    "name": str(tensor_name),
                    "shape": [],
                    "dtype": type(tensor_value).__name__,
                    "element_count": 0,
                    "finite": True,
                }
            )

    total_element_count = sum(int(entry.get("element_count", 0)) for entry in tensor_entries)
    floating_element_count = sum(
        int(entry.get("element_count", 0))
        for entry in tensor_entries
        if entry.get("dtype") in ("float16", "float32", "float64", "bfloat16")
    )
    total_tensor_count = len(tensor_entries)
    omitted_tensor_names: list[str] = []

    if max_tensor_count is not None and int(max_tensor_count) > 0 and total_tensor_count > int(max_tensor_count):
        limit = int(max_tensor_count)
        sorted_by_size = sorted(
            tensor_entries,
            key=lambda entry: (-int(entry.get("element_count", 0)), str(entry.get("name", ""))),
        )
        selected_entries = sorted_by_size[:limit]
        selected_names = {str(entry["name"]) for entry in selected_entries}
        omitted_tensor_names = sorted(
            str(entry["name"]) for entry in tensor_entries if str(entry["name"]) not in selected_names
        )
        tensor_entries = sorted(selected_entries, key=lambda entry: str(entry.get("name", "")))
    # end if

    summary: dict = {
        "model_folder": str(folder_path),
        "family": family,
        "part_name": effective_part_name,
        "available_part_names": model_state.get_available_part_names(folder_path),
        "architecture": _architecture_summary(family, part_state.section_configuration),
        "generation_defaults": _generation_defaults(folder_path),
        "state_location": str(part_state.state_location),
        "state_format": part_state.state_format,
        "available_slot_names": available_slot_names,
        "statistics_slot_name": statistics_slot_name,
        "requested_weight_type": requested_weight_type,
        "tensor_count": total_tensor_count,
        "element_count": total_element_count,
        "floating_element_count": floating_element_count,
        "tensors": tensor_entries,
        "omitted_tensor_names": omitted_tensor_names,
        "omitted_tensor_count": len(omitted_tensor_names),
    }

    if part_state.ema_state is not None:
        summary["ema_difference_from_model"] = _ema_difference_summary(
            part_state.model_state,
            part_state.ema_state,
        )
    return summary


def format_tensor_catalog(summary: dict) -> str:
    """Format the detailed tensor entries of a summary as compact lines.

    Args:
        summary (dict): Model summary from `build_model_summary`.

    Returns:
        str: Compact tensor catalog text.
    """
    lines = []
    for entry in summary.get("tensors", []):
        shape_text = "x".join(str(size) for size in entry.get("shape", []))
        mean_text = entry.get("mean")
        standard_deviation_text = entry.get("standard_deviation")
        l2_text = entry.get("l2_norm")
        absolute_max_text = entry.get("absolute_max")
        zero_fraction_text = entry.get("zero_fraction")
        line = (
            f"{entry.get('name')} | shape={shape_text} | dtype={entry.get('dtype')} | "
            f"numel={entry.get('element_count')} | mean={mean_text} | std={standard_deviation_text} | "
            f"l2={l2_text} | absmax={absolute_max_text} | zero_fraction={zero_fraction_text}"
        )
        lines.append(line)
    omitted_names = summary.get("omitted_tensor_names", [])
    if len(omitted_names) > 0:
        lines.append("omitted_tensor_names: " + ", ".join(str(name) for name in omitted_names))
    return "\n".join(lines)
