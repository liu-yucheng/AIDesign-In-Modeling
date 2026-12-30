"""Model state loading, inspection, and saving helpers for weight-space programming."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import copy
import io
import json
import pathlib
import shutil
import typing
import zipfile

import torch

from aid_in.libs import pretrained
from aid_in.libs.wsp import defaults

_IGNORED_COPY_NAMES = (
    defaults.MODEL_SAVES_FOLDER_NAME,
    "Training-Results",
    "Generation-Results",
    "Evaluation",
    defaults.RESULTS_FOLDER_NAME,
    "log.txt",
    "__pycache__",
    "*.pyc",
    defaults.PROGRAM_FILE_NAME,
    defaults.PROGRAMS_HISTORY_FILE_NAME,
    defaults.REPORT_FILE_NAME,
)
"""File and folder names that are not copied into a new programmed model folder."""


class ModelPartState:
    """State tensors of one part of a model folder."""

    def __init__(
        self,
        model_folder: pathlib.Path,
        part_name: str,
        section_configuration: dict,
        state_location: pathlib.Path,
        state_format: str,
        parallel_prefix: str,
        model_state: dict,
        ema_state: typing.Union[dict, None],
    ) -> None:
        """Initialize the loaded state of one model part.

        Args:
            model_folder (pathlib.Path): Source model folder path.
            part_name (str): Model part name.
            section_configuration (dict): Modelers configuration section of the part.
            state_location (pathlib.Path): Source state file location.
            state_format (str): State format name, either `raw` or `wrapper`.
            parallel_prefix (str): Uniform parallel wrapper prefix of the source keys.
            model_state (dict): Raw model state dictionary with normalized keys.
            ema_state (dict | None): Exponential moving average state dictionary, or None.
        """
        self.model_folder = model_folder
        """Source model folder path."""
        self.part_name = part_name
        """Model part name."""
        self.section_configuration = section_configuration
        """Modelers configuration section of the part."""
        self.state_location = state_location
        """Source state file location."""
        self.state_format = state_format
        """State format name, either `raw` or `wrapper`."""
        self.parallel_prefix = parallel_prefix
        """Uniform parallel wrapper prefix of the source keys."""
        self.model_state = model_state
        """Raw model state dictionary with normalized keys."""
        self.ema_state = ema_state
        """Exponential moving average state dictionary, or None when absent."""

    def get_state(self, slot_name: str) -> dict:
        """Return the state dictionary of a weight slot.

        Args:
            slot_name (str): Weight slot name, either `model` or `ema`.

        Returns:
            dict: State dictionary of the slot.

        Raises:
            ValueError: If the slot name is unsupported or the EMA slot is absent.
        """
        if slot_name == defaults.WEIGHT_TYPE_MODEL:
            result = self.model_state
        elif slot_name == defaults.WEIGHT_TYPE_EMA:
            if self.ema_state is None:
                raise ValueError(f'Model part "{self.part_name}" has no "ema_state_dict"')
            result = self.ema_state
        else:
            raise ValueError(f"Unsupported weight slot name: {slot_name}")
        return result

    def set_state(self, slot_name: str, state_dictionary: dict) -> None:
        """Replace the state dictionary of a weight slot.

        Args:
            slot_name (str): Weight slot name, either `model` or `ema`.
            state_dictionary (dict): Replacement state dictionary.

        Raises:
            ValueError: If the slot name is unsupported or the EMA slot is absent.
        """
        if slot_name == defaults.WEIGHT_TYPE_MODEL:
            self.model_state = state_dictionary
        elif slot_name == defaults.WEIGHT_TYPE_EMA:
            if self.ema_state is None:
                raise ValueError(f'Model part "{self.part_name}" has no "ema_state_dict"')
            self.ema_state = state_dictionary
        else:
            raise ValueError(f"Unsupported weight slot name: {slot_name}")

    def get_slot_names(self, weight_type: str) -> list[str]:
        """Return the selected weight slot names for a weight type.

        The `auto` weight type selects both the raw and EMA slots when both exist.
        The `model` weight type selects only the raw slot.
        The `ema` weight type selects only the EMA slot.

        Args:
            weight_type (str): Weight type name.

        Returns:
            list[str]: Selected weight slot names.

        Raises:
            ValueError: If the weight type is unsupported or the EMA slot is absent.
        """
        weight_name = verify_weight_type(weight_type)

        if weight_name == defaults.WEIGHT_TYPE_MODEL:
            result = [defaults.WEIGHT_TYPE_MODEL]
        elif weight_name == defaults.WEIGHT_TYPE_EMA:
            if self.ema_state is None:
                raise ValueError(f'Model part "{self.part_name}" has no "ema_state_dict"')
            result = [defaults.WEIGHT_TYPE_EMA]
        elif self.ema_state is not None:
            result = [defaults.WEIGHT_TYPE_MODEL, defaults.WEIGHT_TYPE_EMA]
        else:
            result = [defaults.WEIGHT_TYPE_MODEL]
        return result

    def has_distinct_ema(self) -> bool:
        """Return whether the part has a separate EMA state dictionary.

        Returns:
            bool: Whether an EMA state dictionary exists.
        """
        result = self.ema_state is not None
        return result

    def clone_slot_states(self, weight_type: str) -> dict[str, dict]:
        """Return deep tensor copies of the selected slot states.

        Args:
            weight_type (str): Weight type name.

        Returns:
            dict[str, dict]: Mapping from slot name to cloned state dictionary.
        """
        result = {}
        for slot_name in self.get_slot_names(weight_type):
            result[slot_name] = clone_state(self.get_state(slot_name))
        return result


def clone_state(state_dictionary: dict) -> dict:
    """Clone a state dictionary and detach every tensor.

    Args:
        state_dictionary (dict): Source state dictionary.

    Returns:
        dict: Cloned state dictionary with detached tensor copies.
    """
    result = {}
    for name, value in state_dictionary.items():
        if isinstance(value, torch.Tensor):
            result[str(name)] = value.detach().clone()
        else:
            result[str(name)] = copy.deepcopy(value)
    return result


def verify_weight_type(weight_type: typing.Union[str, None]) -> str:
    """Verify and normalize a weight type name.

    Args:
        weight_type (str | None): Weight type name, or None for the default.

    Returns:
        str: Normalized weight type name.

    Raises:
        ValueError: If the weight type is unsupported.
    """
    if weight_type is None:
        result = defaults.DEFAULT_WEIGHT_TYPE
    else:
        result = str(weight_type).strip().lower()

    if result not in defaults.WEIGHT_TYPE_NAMES:
        allowed_text = ", ".join(defaults.WEIGHT_TYPE_NAMES)
        raise ValueError(f"weight_type must be one of: {allowed_text}")
    return result


def load_modelers_configuration(model_folder: typing.Union[str, pathlib.Path]) -> dict:
    """Load the modelers configuration of a model folder.

    Args:
        model_folder (str | pathlib.Path): Model folder path.

    Returns:
        dict: Loaded modelers configuration dictionary.

    Raises:
        FileNotFoundError: If the model folder or configuration file does not exist.
    """
    folder_path = pathlib.Path(str(model_folder)).resolve()
    configuration_location = folder_path / defaults.MODELERS_CONFIGURATION_NAME

    if not configuration_location.is_file():
        raise FileNotFoundError(f"Modelers configuration does not exist: {configuration_location}")

    with open(configuration_location, "r", encoding="utf-8") as configuration_file:
        result = json.load(configuration_file)
    return result


def load_coordinators_configuration(
    model_folder: typing.Union[str, pathlib.Path],
) -> typing.Union[dict, None]:
    """Load the coordinators configuration of a model folder when present.

    Args:
        model_folder (str | pathlib.Path): Model folder path.

    Returns:
        dict | None: Loaded coordinators configuration, or None when absent.
    """
    folder_path = pathlib.Path(str(model_folder)).resolve()
    configuration_location = folder_path / defaults.COORDINATORS_CONFIGURATION_NAME

    if not configuration_location.is_file():
        result = None
    else:
        with open(configuration_location, "r", encoding="utf-8") as configuration_file:
            result = json.load(configuration_file)
    return result


def detect_model_family(model_folder: typing.Union[str, pathlib.Path]) -> str:
    """Detect the model family of a model folder from its configuration and structure file.

    Args:
        model_folder (str | pathlib.Path): Model folder path.

    Returns:
        str: Model family name.

    Raises:
        ValueError: If the model family cannot be determined.
    """
    folder_path = pathlib.Path(str(model_folder)).resolve()
    configuration = load_modelers_configuration(folder_path)

    if "generator" in configuration and "discriminator" in configuration:
        result = defaults.GAN_FAMILY
        return result

    denoiser_configuration = configuration.get("denoiser")
    if not isinstance(denoiser_configuration, dict):
        raise ValueError(f"Cannot determine the model family of: {folder_path}")

    structure_name = str(denoiser_configuration.get("struct_name", "denoiser_struct.py"))
    structure_location = folder_path / structure_name
    structure_text = ""

    if structure_location.is_file():
        structure_text = structure_location.read_text(encoding="utf-8", errors="replace")

    for family_name in (defaults.DDPM_FAMILY, defaults.DIT_FAMILY, defaults.FM_FAMILY):
        if f"aid_in.libs.{family_name}" in structure_text:
            result = family_name
            return result

    if "beta_schedule" in denoiser_configuration or "timestep_count" in denoiser_configuration:
        result = defaults.DDPM_FAMILY
    elif "sigma_min" in denoiser_configuration or "sigma_data" in denoiser_configuration:
        result = defaults.DIT_FAMILY
    elif "time_sampling" in denoiser_configuration or "solver" in denoiser_configuration:
        result = defaults.FM_FAMILY
    else:
        raise ValueError(f"Cannot determine the model family of: {folder_path}")
    return result


def get_available_part_names(model_folder: typing.Union[str, pathlib.Path]) -> list[str]:
    """Return the model part names present in the modelers configuration.

    Args:
        model_folder (str | pathlib.Path): Model folder path.

    Returns:
        list[str]: Model part names in a stable order.
    """
    configuration = load_modelers_configuration(model_folder)
    result = []
    for part_name in ("denoiser", "generator", "discriminator"):
        if isinstance(configuration.get(part_name), dict):
            result.append(part_name)
    return result


def select_part_name(
    model_folder: typing.Union[str, pathlib.Path],
    requested_part_name: typing.Union[str, None] = None,
) -> str:
    """Select a model part name from a requested name or the model folder defaults.

    The default part is `denoiser` for diffusion and flow models and `generator` for GAN models.

    Args:
        model_folder (str | pathlib.Path): Model folder path.
        requested_part_name (str | None): Optional requested part name.

    Returns:
        str: Selected model part name.

    Raises:
        ValueError: If the requested part is not present in the model folder.
    """
    available_names = get_available_part_names(model_folder)

    if requested_part_name is not None:
        part_name = str(requested_part_name).strip()
        if part_name not in available_names:
            allowed_text = ", ".join(available_names)
            raise ValueError(f'Model part "{part_name}" is not available; available parts: {allowed_text}')
        return part_name

    for part_name in defaults.DEFAULT_PART_NAMES:
        if part_name in available_names:
            return part_name

    if len(available_names) > 0:
        return available_names[0]

    raise ValueError(f"No model part is available in: {model_folder}")


def _split_parallel_prefix(state_dictionary: dict) -> tuple[dict, str]:
    """Remove a uniform `module.` prefix from a state dictionary.

    Args:
        state_dictionary (dict): Source state dictionary.

    Returns:
        tuple[dict, str]: Normalized state dictionary and removed prefix.
    """
    keys = list(state_dictionary.keys())
    prefix = "module."

    if len(keys) > 0 and all(str(key).startswith(prefix) for key in keys):
        result = {str(key)[len(prefix) :]: value for key, value in state_dictionary.items()}
    else:
        prefix = ""
        result = {str(key): value for key, value in state_dictionary.items()}
    return result, prefix


def load_state_archive(location: typing.Union[str, pathlib.Path]) -> typing.Any:
    """Load an object from a model state archive or legacy PyTorch file.

    Args:
        location (str | pathlib.Path): Source state file location.

    Returns:
        typing.Any: Loaded object.
    """
    result = pretrained.load_torch_file(location)
    return result


def save_state_archive(source: typing.Any, location: typing.Union[str, pathlib.Path]) -> None:
    """Save an object to a zip-compressed PyTorch state archive.

    Args:
        source (typing.Any): Object to save.
        location (str | pathlib.Path): Target state file location.
    """
    file_location = pathlib.Path(str(location))
    file_location.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    torch.save(source, buffer)
    entry_name = file_location.stem

    with zipfile.ZipFile(
        file_location,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=defaults.CHECKPOINT_COMPRESS_LEVEL,
    ) as archive:
        archive.writestr(entry_name, buffer.getvalue())


def load_model_part_state(
    model_folder: typing.Union[str, pathlib.Path],
    part_name: typing.Union[str, None] = None,
) -> ModelPartState:
    """Load the state dictionaries of one part of a model folder.

    Args:
        model_folder (str | pathlib.Path): Model folder path.
        part_name (str | None): Optional model part name.

    Returns:
        ModelPartState: Loaded state of the model part.

    Raises:
        FileNotFoundError: If the model folder or state file does not exist.
        ValueError: If the state file content is not a usable state dictionary.
    """
    folder_path = pathlib.Path(str(model_folder)).resolve()
    configuration = load_modelers_configuration(folder_path)
    selected_part_name = select_part_name(folder_path, part_name)
    section_configuration = configuration[selected_part_name]
    relative_state_name = str(section_configuration.get("state_name", ""))
    if len(relative_state_name) <= 0:
        raise ValueError(f'Model part "{selected_part_name}" has no state_name')
    state_location = folder_path / pathlib.Path(relative_state_name)

    if not state_location.is_file():
        raise FileNotFoundError(
            f"Model state file does not exist: {state_location}. "
            "Train the model first so that a current state checkpoint exists."
        )

    loaded = load_state_archive(state_location)

    if not isinstance(loaded, dict):
        raise ValueError(f"Model state file does not contain a state dictionary: {state_location}")

    is_wrapper = isinstance(loaded.get("model_state_dict"), dict) or isinstance(loaded.get("ema_state_dict"), dict)

    if is_wrapper:
        state_format = "wrapper"
        raw_model_value = loaded.get("model_state_dict")
        raw_ema_value = loaded.get("ema_state_dict")
        raw_model_state = raw_model_value if isinstance(raw_model_value, dict) else raw_ema_value
        if not isinstance(raw_model_state, dict):
            raise ValueError(f"Model state wrapper contains no usable state dictionary: {state_location}")
        model_state, parallel_prefix = _split_parallel_prefix(raw_model_state)
        if isinstance(raw_ema_value, dict):
            ema_state, _ = _split_parallel_prefix(raw_ema_value)
        else:
            ema_state = None
    else:
        state_format = "raw"
        model_state, parallel_prefix = _split_parallel_prefix(loaded)
        ema_state = None

    result = ModelPartState(
        folder_path,
        selected_part_name,
        section_configuration,
        state_location,
        state_format,
        parallel_prefix,
        model_state,
        ema_state,
    )
    return result


def _resolve_source_slot_state(
    source_location: typing.Union[str, pathlib.Path],
    part_name: str,
    weight_type: str,
    base_directory: typing.Union[str, pathlib.Path, None],
) -> dict:
    """Load a source state dictionary from a model folder or state file.

    Args:
        source_location (str | pathlib.Path): Source model folder or state file path.
        part_name (str): Model part name for a model folder source.
        weight_type (str): Weight type name.
        base_directory (str | pathlib.Path | None): Base directory for relative paths.

    Returns:
        dict: Selected source state dictionary.
    """
    source_path = pathlib.Path(str(source_location))
    if not source_path.is_absolute() and base_directory is not None:
        source_path = pathlib.Path(str(base_directory)) / source_path
    source_path = source_path.resolve()
    weight_name = verify_weight_type(weight_type)

    if source_path.is_dir():
        part_state = load_model_part_state(source_path, part_name)
        if weight_name == defaults.WEIGHT_TYPE_EMA:
            result = clone_state(part_state.get_state(defaults.WEIGHT_TYPE_EMA))
        else:
            result = clone_state(part_state.get_state(defaults.WEIGHT_TYPE_MODEL))
        return result

    if source_path.is_file():
        loaded = load_state_archive(source_path)
        if not isinstance(loaded, dict):
            raise ValueError(f"Source state file does not contain a state dictionary: {source_path}")
        if isinstance(loaded.get("model_state_dict"), dict) or isinstance(loaded.get("ema_state_dict"), dict):
            if weight_name == defaults.WEIGHT_TYPE_EMA:
                raw_value = loaded.get("ema_state_dict")
            else:
                raw_value = loaded.get("model_state_dict", loaded.get("ema_state_dict"))
        else:
            if weight_name == defaults.WEIGHT_TYPE_EMA:
                raise ValueError(f'Source state file has no "ema_state_dict": {source_path}')
            raw_value = loaded
        if not isinstance(raw_value, dict):
            raise ValueError(f"Source state file contains no usable state dictionary: {source_path}")
        result, _ = _split_parallel_prefix(raw_value)
        result = clone_state(result)
        return result

    raise FileNotFoundError(f"Source model or state file does not exist: {source_path}")


def _add_parallel_prefix(state_dictionary: dict, prefix: str) -> dict:
    """Add a uniform parallel wrapper prefix to a state dictionary.

    Args:
        state_dictionary (dict): Normalized state dictionary.
        prefix (str): Prefix to add.

    Returns:
        dict: State dictionary with the prefix when the prefix is not empty.
    """
    if len(prefix) <= 0:
        result = state_dictionary
    else:
        result = {f"{prefix}{name}": value for name, value in state_dictionary.items()}
    return result


def _serialize_part_state(part_state: ModelPartState) -> typing.Any:
    """Create the archive object for a model part state.

    Args:
        part_state (ModelPartState): Model part state.

    Returns:
        typing.Any: Raw state dictionary or wrapper dictionary for saving.
    """
    serialized_model_state = _add_parallel_prefix(part_state.model_state, part_state.parallel_prefix)

    if part_state.state_format == "wrapper":
        if part_state.ema_state is None:
            serialized_ema_state = serialized_model_state
        else:
            serialized_ema_state = _add_parallel_prefix(part_state.ema_state, part_state.parallel_prefix)
        result = {
            "model_state_dict": serialized_model_state,
            "ema_state_dict": serialized_ema_state,
        }
    else:
        result = serialized_model_state
    return result


def _paths_overlap(first_path: pathlib.Path, second_path: pathlib.Path) -> bool:
    """Return whether two paths are equal or one contains the other.

    Args:
        first_path (pathlib.Path): First resolved path.
        second_path (pathlib.Path): Second resolved path.

    Returns:
        bool: Whether the paths overlap.
    """
    if first_path == second_path:
        result = True
    else:
        first_in_second = first_path.is_relative_to(second_path)
        second_in_first = second_path.is_relative_to(first_path)
        result = first_in_second or second_in_first
    return result


def save_model_folder(
    source_folder: typing.Union[str, pathlib.Path],
    output_folder: typing.Union[str, pathlib.Path],
    part_states: dict[str, ModelPartState],
    overwrite: bool = False,
) -> str:
    """Save a programmed model folder with the given model part states.

    The function copies configuration and structure files from the source folder.
    It writes the current state archive of each supplied model part.

    Args:
        source_folder (str | pathlib.Path): Source model folder path.
        output_folder (str | pathlib.Path): Output model folder path.
        part_states (dict[str, ModelPartState]): Model part states to write.
        overwrite (bool): Whether to replace an existing output folder.

    Returns:
        str: Resolved output model folder path.

    Raises:
        FileExistsError: If the output folder exists and overwrite is false.
        ValueError: If the source and output paths overlap.
    """
    source_path = pathlib.Path(str(source_folder)).resolve()
    output_path = pathlib.Path(str(output_folder)).resolve()

    if _paths_overlap(source_path, output_path):
        raise ValueError(f"Output model folder must be separate from the source folder: {output_path}")

    if output_path.exists():
        if not overwrite:
            raise FileExistsError(f"Output model folder already exists: {output_path}")
        if output_path.is_dir():
            shutil.rmtree(output_path)
        else:
            output_path.unlink()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_path, output_path, ignore=shutil.ignore_patterns(*_IGNORED_COPY_NAMES))
    configuration = load_modelers_configuration(output_path)

    for part_name, part_state in part_states.items():
        section_configuration = configuration.get(part_name, part_state.section_configuration)
        relative_state_name = str(section_configuration.get("state_name", ""))
        if len(relative_state_name) <= 0:
            raise ValueError(f'Model part "{part_name}" has no state_name')
        state_location = output_path / pathlib.Path(relative_state_name)
        save_state_archive(_serialize_part_state(part_state), state_location)

    return str(output_path)


def load_source_state(
    source_location: typing.Union[str, pathlib.Path],
    part_name: str,
    weight_type: str = defaults.WEIGHT_TYPE_AUTO,
    base_directory: typing.Union[str, pathlib.Path, None] = None,
) -> dict:
    """Load a source state dictionary for task-vector and interpolation operations.

    Args:
        source_location (str | pathlib.Path): Source model folder or state file path.
        part_name (str): Model part name for a model folder source.
        weight_type (str): Weight type name.
        base_directory (str | pathlib.Path | None): Base directory for relative paths.

    Returns:
        dict: Selected source state dictionary.
    """
    result = _resolve_source_slot_state(source_location, part_name, weight_type, base_directory)
    return result
