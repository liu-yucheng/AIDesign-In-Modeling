"""Model generation evaluation helpers for weight-space programming."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import gc
import math
import pathlib
import typing

import torch
from torchvision import utils as torchvision_utils

from aid_in.libs.wsp import comparison, defaults, model_state


def _finite_or_none(value: typing.Any) -> typing.Union[float, None]:
    """Convert a numeric value into a finite float or None.

    Args:
        value (typing.Any): Numeric value.

    Returns:
        float | None: Finite float value or None.
    """
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        result = None
    else:
        result = numeric_value if math.isfinite(numeric_value) else None
    return result


def _resolve_device(device_name: typing.Union[str, None] = None) -> torch.device:
    """Resolve a device name into a torch device.

    Args:
        device_name (str | None): Device name, one of auto, cpu, or cuda; None means auto.

    Returns:
        torch.device: Resolved torch device.
    """
    requested_name = "auto" if device_name is None else str(device_name).strip().lower()
    if requested_name == "auto":
        result = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif requested_name in ("cpu", "cuda"):
        result = torch.device(requested_name)
    else:
        raise ValueError(f"Unsupported device name: {device_name}")
    return result


def _load_sampling_step_count(
    model_folder: pathlib.Path,
    family: str,
    sampling_steps: typing.Union[int, None],
) -> int:
    """Resolve the sampling step count for generation evaluation.

    Args:
        model_folder (pathlib.Path): Model folder path.
        family (str): Model family name.
        sampling_steps (int | None): Optional explicit sampling step count.

    Returns:
        int: Sampling step count.
    """
    if sampling_steps is not None:
        result = max(1, int(sampling_steps))
        return result

    configuration = model_state.load_coordinators_configuration(model_folder)
    configured_steps = None
    if isinstance(configuration, dict):
        generation_configuration = configuration.get("generation")
        if isinstance(generation_configuration, dict):
            configured_steps = generation_configuration.get("sampling_timestep_count")

    if configured_steps is None:
        if family == defaults.DDPM_FAMILY:
            result = 4
        elif family == defaults.DIT_FAMILY:
            result = 10
        else:
            result = 4
    else:
        result = max(1, int(configured_steps))
    return result


def _build_noise_tensor(
    family: str,
    part_name: str,
    section_configuration: dict,
    sample_count: int,
    seed: int,
) -> torch.Tensor:
    """Build fixed initial noise for generation evaluation.

    Args:
        family (str): Model family name.
        part_name (str): Model part name.
        section_configuration (dict): Modelers configuration section.
        sample_count (int): Number of samples.
        seed (int): Random seed.

    Returns:
        torch.Tensor: Initial noise tensor.
    """
    if family == defaults.GAN_FAMILY and part_name == "generator":
        channel_count = int(section_configuration["noise_channel_count"])
        resolution = int(section_configuration["noise_resolution"])
    else:
        channel_count = int(section_configuration["image_channel_count"])
        resolution = int(section_configuration["image_resolution"])

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    result = torch.randn((int(sample_count), channel_count, resolution, resolution), generator=generator)
    return result


def _generate_samples(
    model_folder: pathlib.Path,
    family: str,
    part_name: str,
    noises: torch.Tensor,
    sampling_steps: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Generate samples from one model folder with fixed noise.

    Args:
        model_folder (pathlib.Path): Model folder path.
        family (str): Model family name.
        part_name (str): Model part name.
        noises (torch.Tensor): Fixed initial noise.
        sampling_steps (int): Sampling step count.
        seed (int): Random seed for stochastic samplers.
        device (torch.device): Execution device.

    Returns:
        torch.Tensor: Generated images on the CPU.
    """
    configuration = model_state.load_modelers_configuration(model_folder)
    section_configuration = dict(configuration[part_name])
    gpu_count = 1 if device.type == "cuda" else 0

    if family == defaults.GAN_FAMILY:
        from aid_in.libs.gan import modelers as gan_modelers

        modeler = gan_modelers.GenModeler(
            model_folder,
            section_configuration,
            device,
            gpu_count,
            train=False,
            aggressive_acceleration=False,
        )
        modeler.load()
        result = modeler.test(noises).detach().float().cpu()
        del modeler
    else:
        if family == defaults.DDPM_FAMILY:
            from aid_in.libs.ddpm import modelers as family_modelers
        elif family == defaults.DIT_FAMILY:
            from aid_in.libs.dit import modelers as family_modelers
        elif family == defaults.FM_FAMILY:
            from aid_in.libs.fm import modelers as family_modelers
        else:
            raise ValueError(f"Unsupported model family: {family}")

        modeler = family_modelers.DenoiserModeler(
            model_folder,
            section_configuration,
            device,
            gpu_count,
            train=False,
            aggressive_acceleration=False,
        )
        modeler.load()
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        result = modeler.generate(noises, int(sampling_steps)).detach().float().cpu()
        del modeler

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def _summarize_samples(samples: torch.Tensor) -> dict:
    """Summarize generated sample tensors.

    Args:
        samples (torch.Tensor): Generated samples on the CPU.

    Returns:
        dict: Shape, finite flag, and scalar and channel statistics.
    """
    float_samples = samples.detach().float()
    finite = bool(torch.isfinite(float_samples).all().item())
    channel_mean = []
    channel_standard_deviation = []
    if float_samples.ndim >= 2:
        for channel_index in range(int(float_samples.shape[1])):
            channel_values = float_samples[:, channel_index]
            channel_mean.append(_finite_or_none(torch.mean(channel_values).item()))
            channel_standard_deviation.append(_finite_or_none(torch.std(channel_values, unbiased=False).item()))
    result = {
        "shape": [int(size) for size in float_samples.shape],
        "finite": finite,
        "mean": _finite_or_none(torch.mean(float_samples).item()) if float_samples.numel() > 0 else None,
        "standard_deviation": (
            _finite_or_none(torch.std(float_samples, unbiased=False).item()) if float_samples.numel() > 0 else None
        ),
        "minimum": _finite_or_none(torch.min(float_samples).item()) if float_samples.numel() > 0 else None,
        "maximum": _finite_or_none(torch.max(float_samples).item()) if float_samples.numel() > 0 else None,
        "mean_absolute_value": (
            _finite_or_none(torch.mean(torch.abs(float_samples)).item()) if float_samples.numel() > 0 else None
        ),
        "saturated_fraction": (
            _finite_or_none(torch.mean((torch.abs(float_samples) >= 0.99).float()).item())
            if float_samples.numel() > 0
            else None
        ),
        "channel_mean": channel_mean,
        "channel_standard_deviation": channel_standard_deviation,
    }
    return result


def _save_preview_grid(samples: torch.Tensor, location: pathlib.Path) -> str:
    """Save a normalized sample grid image.

    Args:
        samples (torch.Tensor): Generated samples.
        location (pathlib.Path): Target image path.

    Returns:
        str: Saved image path.
    """
    location.parent.mkdir(parents=True, exist_ok=True)
    grid = torchvision_utils.make_grid(
        samples.detach().cpu().float(),
        normalize=True,
        value_range=(-1.0, 1.0),
        padding=2,
    )
    torchvision_utils.save_image(grid, str(location))
    return str(location)


def _save_comparison_grid(
    base_samples: torch.Tensor,
    edited_samples: torch.Tensor,
    location: pathlib.Path,
) -> str:
    """Save base and edited sample grids side by side.

    Args:
        base_samples (torch.Tensor): Base generated samples.
        edited_samples (torch.Tensor): Edited generated samples.
        location (pathlib.Path): Target image path.

    Returns:
        str: Saved image path.
    """
    location.parent.mkdir(parents=True, exist_ok=True)
    base_grid = torchvision_utils.make_grid(
        base_samples.detach().cpu().float(),
        normalize=True,
        value_range=(-1.0, 1.0),
        padding=2,
    )
    edited_grid = torchvision_utils.make_grid(
        edited_samples.detach().cpu().float(),
        normalize=True,
        value_range=(-1.0, 1.0),
        padding=2,
    )
    combined = torch.cat([base_grid, edited_grid], dim=-1)
    torchvision_utils.save_image(combined, str(location))
    return str(location)


def _compare_samples(base_samples: torch.Tensor, edited_samples: torch.Tensor) -> dict:
    """Compare base and edited generated sample tensors.

    Args:
        base_samples (torch.Tensor): Base generated samples.
        edited_samples (torch.Tensor): Edited generated samples.

    Returns:
        dict: Difference statistics.
    """
    if tuple(base_samples.shape) != tuple(edited_samples.shape):
        raise ValueError(
            f"Generated sample shapes differ: base {tuple(base_samples.shape)} and edited "
            f"{tuple(edited_samples.shape)}"
        )

    base_float = base_samples.detach().float().reshape(-1)
    edited_float = edited_samples.detach().float().reshape(-1)
    difference = edited_float - base_float
    element_count = int(base_float.numel())
    base_squared_sum = float(torch.sum(base_float * base_float).item()) if element_count > 0 else 0.0
    delta_squared_sum = float(torch.sum(difference * difference).item()) if element_count > 0 else 0.0
    absolute_sum = float(torch.sum(torch.abs(difference)).item()) if element_count > 0 else 0.0
    max_absolute = float(torch.max(torch.abs(difference)).item()) if element_count > 0 else 0.0
    delta_norm = math.sqrt(max(0.0, delta_squared_sum))
    base_norm = math.sqrt(max(0.0, base_squared_sum))
    result = {
        "mean_abs_difference": absolute_sum / float(max(1, element_count)),
        "max_abs_difference": max_absolute,
        "rms_difference": math.sqrt(max(0.0, delta_squared_sum / float(max(1, element_count)))),
        "output_l2_difference": delta_norm,
        "relative_difference": delta_norm / max(base_norm, 1e-12),
        "changed_element_fraction": (
            float(torch.count_nonzero(torch.abs(difference) > 1e-9).item()) / float(max(1, element_count))
            if element_count > 0
            else 0.0
        ),
    }
    return result


def evaluate_models(
    base_model_folder: typing.Union[str, pathlib.Path],
    edited_model_folder: typing.Union[str, pathlib.Path],
    part_name: typing.Union[str, None] = None,
    sample_count: int = 4,
    sampling_steps: typing.Union[int, None] = None,
    seed: int = 0,
    output_folder: typing.Union[str, pathlib.Path, None] = None,
    device_name: typing.Union[str, None] = None,
) -> dict:
    """Generate fixed-noise samples from base and edited models and compare them.

    Args:
        base_model_folder (str | pathlib.Path): Base model folder path.
        edited_model_folder (str | pathlib.Path): Edited model folder path.
        part_name (str | None): Optional model part name.
        sample_count (int): Number of generated samples.
        sampling_steps (int | None): Optional sampling step count override.
        seed (int): Random seed for noise and stochastic sampling.
        output_folder (str | pathlib.Path | None): Optional folder for preview images.
        device_name (str | None): Execution device name, one of auto, cpu, or cuda.

    Returns:
        dict: Evaluation metrics, preview file locations, and weight comparison.
    """
    base_folder = pathlib.Path(str(base_model_folder)).resolve()
    edited_folder = pathlib.Path(str(edited_model_folder)).resolve()
    family = model_state.detect_model_family(base_folder)
    edited_family = model_state.detect_model_family(edited_folder)
    if family != edited_family:
        raise ValueError(f"Model families differ: base {family} and edited {edited_family}")

    effective_part_name = model_state.select_part_name(base_folder, part_name)
    if family == defaults.GAN_FAMILY and effective_part_name != "generator":
        raise ValueError("Generation evaluation for a GAN model requires the generator part")

    base_configuration = model_state.load_modelers_configuration(base_folder)
    base_section_configuration = base_configuration[effective_part_name]
    edited_configuration = model_state.load_modelers_configuration(edited_folder)
    if effective_part_name not in edited_configuration:
        raise ValueError(f'Edited model has no model part "{effective_part_name}"')

    resolved_sample_count = max(1, int(sample_count))
    resolved_sampling_steps = _load_sampling_step_count(base_folder, family, sampling_steps)
    device = _resolve_device(device_name)
    noises = _build_noise_tensor(
        family,
        effective_part_name,
        base_section_configuration,
        resolved_sample_count,
        int(seed),
    )
    random_state = torch.get_rng_state()
    cuda_random_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    try:
        base_samples = _generate_samples(
            base_folder,
            family,
            effective_part_name,
            noises,
            resolved_sampling_steps,
            int(seed),
            device,
        )
        edited_samples = _generate_samples(
            edited_folder,
            family,
            effective_part_name,
            noises,
            resolved_sampling_steps,
            int(seed),
            device,
        )
    finally:
        torch.set_rng_state(random_state)
        if cuda_random_states is not None:
            torch.cuda.set_rng_state_all(cuda_random_states)

    base_statistics = _summarize_samples(base_samples)
    edited_statistics = _summarize_samples(edited_samples)
    difference_statistics = _compare_samples(base_samples, edited_samples)
    preview_files: dict[str, typing.Union[str, None]] = {
        "base_samples": None,
        "edited_samples": None,
        "comparison_samples": None,
    }

    if output_folder is not None:
        results_folder = pathlib.Path(str(output_folder)).resolve()
        preview_files["base_samples"] = _save_preview_grid(base_samples, results_folder / "base_samples.png")
        preview_files["edited_samples"] = _save_preview_grid(edited_samples, results_folder / "edited_samples.png")
        preview_files["comparison_samples"] = _save_comparison_grid(
            base_samples,
            edited_samples,
            results_folder / "comparison_samples.png",
        )

    weight_comparison = comparison.compare_models(
        base_folder,
        edited_folder,
        effective_part_name,
        defaults.WEIGHT_TYPE_AUTO,
        max_tensor_count=10,
    )
    result = {
        "base_model_path": str(base_folder),
        "edited_model_path": str(edited_folder),
        "family": family,
        "part_name": effective_part_name,
        "sample_count": resolved_sample_count,
        "sampling_steps": resolved_sampling_steps,
        "seed": int(seed),
        "device": str(device),
        "base_samples": base_statistics,
        "edited_samples": edited_statistics,
        "sample_difference": difference_statistics,
        "preview_files": preview_files,
        "weight_comparison": weight_comparison,
    }
    return result


def condense_evaluation(evaluation: dict) -> dict:
    """Condense an evaluation report for language model feedback.

    Args:
        evaluation (dict): Evaluation report from `evaluate_models`.

    Returns:
        dict: Condensed evaluation summary.
    """
    weight_comparison = evaluation.get("weight_comparison", {})
    condensed_weight_slots = {}
    for slot_name, slot_report in weight_comparison.get("slots", {}).items():
        condensed_weight_slots[slot_name] = {
            "changed_tensor_count": slot_report.get("changed_tensor_count"),
            "changed_element_count": slot_report.get("changed_element_count"),
            "changed_fraction": slot_report.get("changed_fraction"),
            "delta_l2_norm": slot_report.get("delta_l2_norm"),
            "relative_change": slot_report.get("relative_change"),
        }
    result = {
        "family": evaluation.get("family"),
        "part_name": evaluation.get("part_name"),
        "sample_count": evaluation.get("sample_count"),
        "sampling_steps": evaluation.get("sampling_steps"),
        "seed": evaluation.get("seed"),
        "base_samples": evaluation.get("base_samples"),
        "edited_samples": evaluation.get("edited_samples"),
        "sample_difference": evaluation.get("sample_difference"),
        "preview_files": evaluation.get("preview_files"),
        "weight_comparison": {
            "part_name": weight_comparison.get("part_name"),
            "weight_type": weight_comparison.get("weight_type"),
            "slots": condensed_weight_slots,
        },
    }
    return result
