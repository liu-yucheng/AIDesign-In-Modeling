"""Declarative weight-space operations used by weight-space programs."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import math
import re
import typing
import zlib

import torch

from aid_in.libs.wsp import defaults, model_state
from aid_in.libs.wsp.errors import WeightProgramError

_COMMON_FIELDS = ("op", "params", "slice", "allow_empty")
"""Operation fields shared by every operation."""

_OPERATION_FIELDS: dict[str, tuple[str, ...]] = {
    "scale": ("factor",),
    "shift": ("value",),
    "fill": ("value",),
    "clamp": ("minimum", "maximum"),
    "add_noise": ("standard_deviation", "seed"),
    "normalize": ("mode",),
    "low_rank_add": ("scale", "rank", "seed", "left", "right"),
    "prune": ("fraction", "dimension"),
    "task_vector": ("source_model", "factor", "source_weight_type", "source_part"),
    "interpolate": ("source_model", "alpha", "source_weight_type", "source_part"),
    "copy": ("source_params", "source_model", "source_weight_type", "source_part"),
}
"""Allowed operation-specific fields for each operation."""

_OPERATION_DESCRIPTIONS: dict[str, str] = {
    "scale": "Multiply selected tensor values by a scalar factor.",
    "shift": "Add a scalar value to selected tensor values.",
    "fill": "Replace selected tensor values with a constant value, zero by default.",
    "clamp": "Clamp selected tensor values to optional minimum and maximum bounds.",
    "add_noise": "Add deterministic Gaussian noise with a standard deviation and seed.",
    "normalize": "Rescale tensor values to the original L2 norm or the original row norms.",
    "low_rank_add": "Add a scaled rank-limited outer product to a matrix-shaped tensor.",
    "prune": "Set the smallest-magnitude values, rows, or columns to zero.",
    "task_vector": "Add a scaled difference between another state and the base state.",
    "interpolate": "Blend the current tensor toward a tensor from another model.",
    "copy": "Copy a same-shape tensor from another model or from the base state.",
}
"""Short descriptions of the weight-space operations."""

_SLICE_OPERATIONS = ("scale", "shift", "fill", "clamp", "add_noise", "normalize")
"""Operations that support an optional tensor slice."""

_SOURCE_OPERATIONS = ("task_vector", "interpolate", "copy")
"""Operations that use a source model or base state."""


def get_operation_schema() -> dict:
    """Return a JSON-serializable description of weight-space operations and guards.

    Returns:
        dict: Operation schema, program fields, guard fields, and an example program.
    """
    operations = {}
    for operation_name in _OPERATION_FIELDS:
        operations[operation_name] = {
            "description": _OPERATION_DESCRIPTIONS[operation_name],
            "fields": {
                "op": "Operation name.",
                "params": "Regular expression searched in tensor names.",
                "slice": "Optional list of per-dimension null, integer, or [start, end, step] slice items.",
                "allow_empty": "Whether to allow a selector that matches no editable tensor.",
            },
            "operation_fields": list(_OPERATION_FIELDS[operation_name]),
        }
    result = {
        "version": defaults.DEFAULT_PROGRAM_VERSION,
        "program_fields": {
            "version": "Schema version, currently 1.",
            "description": "Optional short description of the edit.",
            "part": "Optional model part name; defaults to denoiser or generator.",
            "weight_type": "One of auto, model, or ema; defaults to auto.",
            "operations": "Ordered list of operations.",
            "guards": "Optional post-conditions.",
        },
        "operations": operations,
        "operation_notes": {
            "task_vector": (
                "New tensor = current tensor + factor * (source tensor - original base tensor). "
                "Use a negative factor to negate a task vector."
            ),
            "interpolate": "New tensor = (1 - alpha) * current tensor + alpha * source tensor.",
            "low_rank_add": (
                "Target shape must have at least two dimensions. The tensor is viewed as a matrix with "
                "shape [first dimension, remaining element count]. Random factors are deterministic."
            ),
            "prune": (
                "fraction is in (0, 1]. Without dimension, the smallest absolute values are zeroed. "
                "With dimension 0 or 1, the smallest-norm rows or columns are zeroed."
            ),
            "normalize": "Modes are l2 for the whole tensor norm and rows for per-row norms relative to base.",
            "copy": "Without source_model, the tensor is copied from the original base state of the same part.",
        },
        "guards": {
            "require_finite": "Whether all edited tensors must remain finite; defaults to true.",
            "max_changed_fraction": "Maximum fraction of changed tensor elements in [0, 1].",
            "max_relative_change": "Maximum ratio of delta L2 norm to base L2 norm.",
            "preserve": "List of regular expressions for tensor names that must not change.",
        },
        "example_program": {
            "version": 1,
            "description": "Small example edit of decoder projection weights.",
            "part": "denoiser",
            "weight_type": "auto",
            "operations": [
                {
                    "op": "scale",
                    "params": ".*decoder.*weight$",
                    "factor": 1.01,
                }
            ],
            "guards": {
                "require_finite": True,
                "max_changed_fraction": 0.25,
            },
        },
    }
    return result


def format_operation_reference() -> str:
    """Format the operation schema as compact text for a language model prompt.

    Returns:
        str: Human-readable operation reference.
    """
    schema = get_operation_schema()
    lines = ["Weight-space program JSON fields:"]
    for field_name, field_text in schema["program_fields"].items():
        lines.append(f"- {field_name}: {field_text}")
    lines.append("Operations:")
    for operation_name, operation_data in schema["operations"].items():
        fields_text = ", ".join(operation_data["operation_fields"])
        lines.append(f"- {operation_name}: {operation_data['description']} Fields: {fields_text}")
    lines.append("Notes:")
    for operation_name, note_text in schema["operation_notes"].items():
        lines.append(f"- {operation_name}: {note_text}")
    lines.append("Guards:")
    for guard_name, guard_text in schema["guards"].items():
        lines.append(f"- {guard_name}: {guard_text}")
    return "\n".join(lines)


def _is_number(value: typing.Any) -> bool:
    """Return whether a value is an integer or float and not a boolean.

    Args:
        value (typing.Any): Value to check.

    Returns:
        bool: Whether the value is a number.
    """
    result = isinstance(value, (int, float)) and not isinstance(value, bool)
    return result


def _verify_number(
    operation: dict,
    field_name: str,
    required: bool = True,
    default: typing.Union[float, None] = None,
    minimum: typing.Union[float, None] = None,
    maximum: typing.Union[float, None] = None,
) -> typing.Union[float, None]:
    """Verify an optional or required numeric field of an operation.

    Args:
        operation (dict): Operation dictionary.
        field_name (str): Field name.
        required (bool): Whether the field must be present.
        default (float | None): Default value when the field is absent.
        minimum (float | None): Optional inclusive minimum.
        maximum (float | None): Optional inclusive maximum.

    Returns:
        float | None: Verified numeric value or None when absent.

    Raises:
        WeightProgramError: If the field is invalid.
    """
    if field_name not in operation or operation[field_name] is None:
        if required:
            raise WeightProgramError(f'Operation "{operation.get("op")}" requires field "{field_name}"')
        return default

    value = operation[field_name]
    if not _is_number(value):
        raise WeightProgramError(f'Field "{field_name}" must be a number')

    numeric_value = float(value)
    if not math.isfinite(numeric_value):
        raise WeightProgramError(f'Field "{field_name}" must be finite')
    if minimum is not None and numeric_value < minimum:
        raise WeightProgramError(f'Field "{field_name}" must be at least {minimum}')
    if maximum is not None and numeric_value > maximum:
        raise WeightProgramError(f'Field "{field_name}" must be at most {maximum}')
    result = numeric_value
    return result


def _verify_integer(
    operation: dict,
    field_name: str,
    required: bool = False,
    default: typing.Union[int, None] = None,
    minimum: typing.Union[int, None] = None,
) -> typing.Union[int, None]:
    """Verify an optional integer field of an operation.

    Args:
        operation (dict): Operation dictionary.
        field_name (str): Field name.
        required (bool): Whether the field must be present.
        default (int | None): Default value when the field is absent.
        minimum (int | None): Optional inclusive minimum.

    Returns:
        int | None: Verified integer or None when absent.

    Raises:
        WeightProgramError: If the field is invalid.
    """
    if field_name not in operation or operation[field_name] is None:
        if required:
            raise WeightProgramError(f'Operation "{operation.get("op")}" requires field "{field_name}"')
        return default

    value = operation[field_name]
    if isinstance(value, bool) or not isinstance(value, int):
        raise WeightProgramError(f'Field "{field_name}" must be an integer')
    if minimum is not None and value < minimum:
        raise WeightProgramError(f'Field "{field_name}" must be at least {minimum}')
    result = value
    return result


def verify_operation(operation: typing.Any) -> None:
    """Verify the structure and fields of one weight-space operation.

    Args:
        operation (typing.Any): Operation value to verify.

    Raises:
        WeightProgramError: If the operation is invalid.
    """
    if not isinstance(operation, dict):
        raise WeightProgramError("Each operation must be a JSON object")
    operation_name = operation.get("op")
    if operation_name not in _OPERATION_FIELDS:
        allowed_text = ", ".join(_OPERATION_FIELDS)
        raise WeightProgramError(f'Unknown operation "{operation_name}"; allowed operations: {allowed_text}')

    allowed_fields = set(_COMMON_FIELDS) | set(_OPERATION_FIELDS[str(operation_name)])
    unknown_fields = sorted(set(operation.keys()) - allowed_fields)
    if len(unknown_fields) > 0:
        unknown_text = ", ".join(str(name) for name in unknown_fields)
        raise WeightProgramError(f'Operation "{operation_name}" has unknown fields: {unknown_text}')

    params = operation.get("params")
    if not isinstance(params, str) or len(params) <= 0:
        raise WeightProgramError(f'Operation "{operation_name}" requires a non-empty "params" pattern')
    compile_parameter_pattern(params)

    if "allow_empty" in operation and not isinstance(operation["allow_empty"], bool):
        raise WeightProgramError('Field "allow_empty" must be a boolean')

    if "slice" in operation:
        if operation_name not in _SLICE_OPERATIONS:
            raise WeightProgramError(f'Operation "{operation_name}" does not support "slice"')
        verify_slice_specification(operation["slice"])

    if operation_name == "scale":
        _verify_number(operation, "factor")
    elif operation_name == "shift":
        _verify_number(operation, "value")
    elif operation_name == "fill":
        _verify_number(operation, "value", required=False, default=0.0)
    elif operation_name == "clamp":
        minimum = _verify_number(operation, "minimum", required=False)
        maximum = _verify_number(operation, "maximum", required=False)
        if minimum is None and maximum is None:
            raise WeightProgramError('Operation "clamp" requires "minimum" or "maximum"')
        if minimum is not None and maximum is not None and minimum > maximum:
            raise WeightProgramError('Operation "clamp" requires minimum <= maximum')
    elif operation_name == "add_noise":
        _verify_number(operation, "standard_deviation", minimum=0.0)
        _verify_integer(operation, "seed", minimum=0)
    elif operation_name == "normalize":
        mode = operation.get("mode", "l2")
        if mode not in ("l2", "rows"):
            raise WeightProgramError('Operation "normalize" mode must be "l2" or "rows"')
    elif operation_name == "low_rank_add":
        _verify_number(operation, "scale", required=False, default=1.0)
        rank = _verify_integer(operation, "rank", minimum=1)
        _verify_integer(operation, "seed", minimum=0)
        left_value = operation.get("left")
        right_value = operation.get("right")
        if (left_value is None) != (right_value is None):
            raise WeightProgramError('Operation "low_rank_add" requires both "left" and "right" or neither')
        if left_value is not None:
            if not isinstance(left_value, list) or not isinstance(right_value, list):
                raise WeightProgramError('Operation "low_rank_add" matrices must be nested lists')
            if len(left_value) == 0 or len(right_value) == 0:
                raise WeightProgramError('Operation "low_rank_add" matrices must not be empty')
            if not all(isinstance(row, list) and len(row) == len(left_value[0]) for row in left_value):
                raise WeightProgramError('Operation "low_rank_add" left matrix must be rectangular')
            if not all(isinstance(row, list) and len(row) == len(right_value[0]) for row in right_value):
                raise WeightProgramError('Operation "low_rank_add" right matrix must be rectangular')
            left_rank = len(left_value[0])
            right_rank = len(right_value)
            if left_rank != right_rank:
                raise WeightProgramError('Operation "low_rank_add" matrix ranks must match')
            if rank is not None and int(rank) != left_rank:
                raise WeightProgramError('Operation "low_rank_add" rank must match provided matrices')
    elif operation_name == "prune":
        _verify_number(operation, "fraction", minimum=0.0, maximum=1.0)
        fraction = float(operation["fraction"])
        if fraction <= 0.0:
            raise WeightProgramError('Operation "prune" fraction must be greater than zero')
        dimension = operation.get("dimension")
        if dimension is not None and (isinstance(dimension, bool) or dimension not in (0, 1)):
            raise WeightProgramError('Operation "prune" dimension must be 0, 1, or null')
    elif operation_name == "task_vector":
        _verify_source_name(operation)
        _verify_number(operation, "factor")
        _verify_weight_type_field(operation)
    elif operation_name == "interpolate":
        _verify_source_name(operation)
        _verify_number(operation, "alpha")
        _verify_weight_type_field(operation)
    elif operation_name == "copy":
        source_params = operation.get("source_params")
        if not isinstance(source_params, str) or len(source_params) <= 0:
            raise WeightProgramError('Operation "copy" requires a non-empty "source_params" pattern')
        compile_parameter_pattern(source_params)
        if "source_model" in operation and operation["source_model"] is not None:
            if not isinstance(operation["source_model"], str) or len(operation["source_model"]) <= 0:
                raise WeightProgramError('Operation "copy" source_model must be a non-empty string')
        _verify_weight_type_field(operation)
    # end if


def _verify_source_name(operation: dict) -> None:
    """Verify the required source_model field of an operation.

    Args:
        operation (dict): Operation dictionary.

    Raises:
        WeightProgramError: If the field is missing or invalid.
    """
    source_model = operation.get("source_model")
    if not isinstance(source_model, str) or len(source_model.strip()) <= 0:
        raise WeightProgramError(f'Operation "{operation.get("op")}" requires a non-empty "source_model"')
    source_part = operation.get("source_part")
    if source_part is not None and (not isinstance(source_part, str) or len(source_part.strip()) <= 0):
        raise WeightProgramError(f'Operation "{operation.get("op")}" source_part must be a non-empty string')


def _verify_weight_type_field(operation: dict) -> None:
    """Verify an optional source_weight_type field of an operation.

    Args:
        operation (dict): Operation dictionary.

    Raises:
        WeightProgramError: If the field is invalid.
    """
    if "source_weight_type" in operation and operation["source_weight_type"] is not None:
        weight_type = str(operation["source_weight_type"]).strip().lower()
        if weight_type not in defaults.WEIGHT_TYPE_NAMES:
            allowed_text = ", ".join(defaults.WEIGHT_TYPE_NAMES)
            raise WeightProgramError(f"source_weight_type must be one of: {allowed_text}")


def verify_slice_specification(slice_specification: typing.Any) -> None:
    """Verify an operation slice specification.

    Args:
        slice_specification (typing.Any): Slice specification to verify.

    Raises:
        WeightProgramError: If the slice specification is invalid.
    """
    if not isinstance(slice_specification, list):
        raise WeightProgramError('Field "slice" must be a list')

    for item in slice_specification:
        if item is None:
            continue
        if isinstance(item, bool):
            raise WeightProgramError('Field "slice" items must be null, integer, or range lists')
        if isinstance(item, int):
            continue
        if isinstance(item, list) and len(item) in (2, 3):
            for part in item:
                if part is not None and (isinstance(part, bool) or not isinstance(part, int)):
                    raise WeightProgramError('Field "slice" range items must be integers or null')
            if len(item) == 3 and item[2] is not None and item[2] == 0:
                raise WeightProgramError('Field "slice" step must not be zero')
            continue
        raise WeightProgramError('Field "slice" items must be null, integer, or range lists')


def compile_parameter_pattern(pattern: str) -> re.Pattern:
    """Compile a tensor name regular expression.

    Args:
        pattern (str): Regular expression searched in tensor names.

    Returns:
        re.Pattern: Compiled pattern.

    Raises:
        WeightProgramError: If the pattern is invalid.
    """
    try:
        result = re.compile(pattern)
    except re.error as pattern_error:
        raise WeightProgramError(f'Invalid tensor name pattern "{pattern}": {pattern_error}') from pattern_error
    return result


def find_matching_names(state_dictionary: dict, pattern: str) -> tuple[list[str], list[str]]:
    """Find floating and non-floating tensor names that match a pattern.

    Args:
        state_dictionary (dict): State dictionary.
        pattern (str): Regular expression searched in tensor names.

    Returns:
        tuple[list[str], list[str]]: Sorted floating tensor names and sorted non-floating tensor names.
    """
    compiled = compile_parameter_pattern(pattern)
    floating_names = []
    skipped_names = []

    for name, value in state_dictionary.items():
        tensor_name = str(name)
        if isinstance(value, torch.Tensor) and compiled.search(tensor_name):
            if value.is_floating_point():
                floating_names.append(tensor_name)
            else:
                skipped_names.append(tensor_name)
        elif not isinstance(value, torch.Tensor) and compiled.search(tensor_name):
            skipped_names.append(tensor_name)

    floating_names.sort()
    skipped_names.sort()
    result = floating_names, skipped_names
    return result


def _parse_dimension_item(item: typing.Any, dimension_size: int) -> typing.Union[int, slice]:
    """Convert one slice item into an integer index or a slice.

    Args:
        item (typing.Any): Slice item.
        dimension_size (int): Size of the selected tensor dimension.

    Returns:
        int | slice: Converted item.
    """
    if item is None:
        result: typing.Union[int, slice] = slice(None)
    elif isinstance(item, int):
        index = item
        if index < 0:
            index += dimension_size
        result = index
    else:
        start = item[0]
        end = item[1]
        step = item[2] if len(item) == 3 else None
        result = slice(start, end, step)
    return result


def parse_tensor_slice(
    slice_specification: typing.Union[list, None],
    tensor_shape: torch.Size,
) -> tuple:
    """Parse an operation slice specification for a tensor shape.

    Args:
        slice_specification (list | None): Slice specification, or None for the full tensor.
        tensor_shape (torch.Size): Tensor shape.

    Returns:
        tuple: Index tuple for tensor selection.

    Raises:
        WeightProgramError: If the slice specification is longer than the tensor rank.
    """
    if slice_specification is None:
        result = tuple(slice(None) for _ in tensor_shape)
        return result

    if len(slice_specification) > len(tensor_shape):
        raise WeightProgramError(
            f"Slice specification rank {len(slice_specification)} exceeds tensor rank {len(tensor_shape)}"
        )

    items = []
    for dimension_index, dimension_size in enumerate(tensor_shape):
        if dimension_index < len(slice_specification):
            item = slice_specification[dimension_index]
        else:
            item = None
        items.append(_parse_dimension_item(item, int(dimension_size)))

    result = tuple(items)
    return result


def _deterministic_seed(seed: int, tensor_name: str, operation_index: int) -> int:
    """Build a deterministic generator seed for a tensor operation.

    Args:
        seed (int): User-provided base seed.
        tensor_name (str): Tensor name.
        operation_index (int): Index of the operation in the program.

    Returns:
        int: Non-negative generator seed.
    """
    name_hash = zlib.crc32(tensor_name.encode("utf-8"))
    result = int((int(seed) + name_hash + int(operation_index) * 1000003) % (2**31 - 1))
    return result


def _deterministic_noise(
    shape: torch.Size,
    seed: int,
    tensor_name: str,
    operation_index: int,
    reference_tensor: torch.Tensor,
) -> torch.Tensor:
    """Generate deterministic Gaussian noise for a tensor.

    Args:
        shape (torch.Size): Noise shape.
        seed (int): User-provided base seed.
        tensor_name (str): Tensor name.
        operation_index (int): Index of the operation in the program.
        reference_tensor (torch.Tensor): Tensor that provides device and dtype.

    Returns:
        torch.Tensor: Deterministic noise tensor.
    """
    generator = torch.Generator(device="cpu")
    generator.manual_seed(_deterministic_seed(seed, tensor_name, operation_index))
    noise = torch.randn(tuple(int(size) for size in shape), generator=generator, dtype=torch.float32)
    result = noise.to(device=reference_tensor.device, dtype=reference_tensor.dtype)
    return result


def _to_nested_matrix(value: typing.Any) -> torch.Tensor:
    """Convert a nested list into a floating point matrix tensor.

    Args:
        value (typing.Any): Nested list from an operation field.

    Returns:
        torch.Tensor: Floating point matrix tensor.

    Raises:
        WeightProgramError: If the value is not a valid numeric matrix.
    """
    try:
        result = torch.tensor(value, dtype=torch.float32)
    except (TypeError, ValueError, RuntimeError) as tensor_error:
        raise WeightProgramError(f"Invalid matrix field: {tensor_error}") from tensor_error
    if result.ndim != 2:
        raise WeightProgramError("Matrix fields must be rectangular two-dimensional lists")
    return result


def _apply_elementwise_operation(
    operation: dict,
    state_dictionary: dict,
    base_state_dictionary: dict,
    operation_index: int,
    operation_name: str,
    matching_names: list[str],
) -> dict:
    """Apply an elementwise or whole-tensor operation to matching tensors.

    Args:
        operation (dict): Operation dictionary.
        state_dictionary (dict): Working state dictionary modified in place.
        base_state_dictionary (dict): Base state dictionary of the same slot.
        operation_index (int): Operation index in the program.
        operation_name (str): Operation name.
        matching_names (list[str]): Matching floating tensor names.

    Returns:
        dict: Operation notes.
    """
    notes: dict = {}
    slice_specification = operation.get("slice")

    for tensor_name in matching_names:
        tensor = state_dictionary[tensor_name]
        selection = parse_tensor_slice(slice_specification, tensor.shape)
        selected_view = tensor[selection]

        if operation_name == "scale":
            factor = float(operation["factor"])
            tensor[selection] = selected_view * factor
        elif operation_name == "shift":
            value = float(operation["value"])
            tensor[selection] = selected_view + value
        elif operation_name == "fill":
            value = float(operation.get("value", 0.0))
            tensor[selection] = torch.full_like(selected_view, value)
        elif operation_name == "clamp":
            minimum = operation.get("minimum")
            maximum = operation.get("maximum")
            edited_view = selected_view
            if minimum is not None:
                edited_view = torch.clamp(edited_view, min=float(minimum))
            if maximum is not None:
                edited_view = torch.clamp(edited_view, max=float(maximum))
            tensor[selection] = edited_view
        elif operation_name == "add_noise":
            standard_deviation = float(operation["standard_deviation"])
            seed = int(operation.get("seed", 0) or 0)
            noise = _deterministic_noise(selected_view.shape, seed, tensor_name, operation_index, selected_view)
            tensor[selection] = selected_view + noise * standard_deviation
        elif operation_name == "normalize":
            mode = str(operation.get("mode", "l2"))
            base_tensor = base_state_dictionary.get(tensor_name)
            if not isinstance(base_tensor, torch.Tensor):
                raise WeightProgramError(f'Tensor "{tensor_name}" is absent from the base state')
            base_selection = parse_tensor_slice(slice_specification, base_tensor.shape)
            base_view = base_tensor[base_selection]
            if tuple(base_view.shape) != tuple(selected_view.shape):
                raise WeightProgramError(f'Slice shape mismatch for tensor "{tensor_name}" during normalization')
            if mode == "l2":
                base_norm = torch.linalg.vector_norm(base_view.detach().float())
                current_norm = torch.linalg.vector_norm(selected_view.detach().float())
                scale_factor = float(base_norm / torch.clamp(current_norm, min=1e-12))
                tensor[selection] = selected_view * scale_factor
            else:
                matrix_view = selected_view.reshape(selected_view.shape[0], -1)
                base_matrix_view = base_view.reshape(base_view.shape[0], -1)
                base_norms = torch.linalg.vector_norm(base_matrix_view.detach().float(), dim=1)
                current_norms = torch.linalg.vector_norm(matrix_view.detach().float(), dim=1)
                scale_factors = base_norms / torch.clamp(current_norms, min=1e-12)
                scale_factors = scale_factors.to(device=selected_view.device).reshape(-1, 1)
                edited_view = (matrix_view.float() * scale_factors).reshape(selected_view.shape)
                tensor[selection] = edited_view.to(dtype=tensor.dtype)
        # end if
    # end for

    return notes


def _apply_low_rank_add(
    operation: dict,
    state_dictionary: dict,
    operation_index: int,
    matching_names: list[str],
) -> dict:
    """Apply a low-rank outer-product addition to matching tensors.

    Args:
        operation (dict): Operation dictionary.
        state_dictionary (dict): Working state dictionary modified in place.
        operation_index (int): Operation index in the program.
        matching_names (list[str]): Matching floating tensor names.

    Returns:
        dict: Operation notes.

    Raises:
        WeightProgramError: If a tensor has an incompatible rank or shape.
    """
    scale_value = float(operation.get("scale", 1.0))
    rank = int(operation.get("rank", 1) or 1)
    seed = int(operation.get("seed", 0) or 0)
    has_matrices = operation.get("left") is not None and operation.get("right") is not None
    provided_left = _to_nested_matrix(operation["left"]) if has_matrices else None
    provided_right = _to_nested_matrix(operation["right"]) if has_matrices else None
    notes: dict = {"skipped_incompatible_names": []}
    edited_count = 0

    for tensor_name in matching_names:
        tensor = state_dictionary[tensor_name]
        if tensor.ndim < 2:
            notes["skipped_incompatible_names"].append(tensor_name)
            continue
        row_count = int(tensor.shape[0])
        column_count = int(tensor.numel() // max(1, row_count))
        generator = torch.Generator(device="cpu")
        generator.manual_seed(_deterministic_seed(seed, tensor_name, operation_index))

        if has_matrices:
            left_matrix = provided_left
            right_matrix = provided_right
            assert left_matrix is not None and right_matrix is not None
            if int(left_matrix.shape[0]) != row_count or int(right_matrix.shape[1]) != column_count:
                raise WeightProgramError(
                    f'low_rank_add matrices do not match tensor "{tensor_name}" with matrix shape '
                    f"[{row_count}, {column_count}]"
                )
            if int(left_matrix.shape[1]) != int(right_matrix.shape[0]):
                raise WeightProgramError("low_rank_add matrix inner dimensions do not match")
        else:
            left_matrix = torch.randn((row_count, rank), generator=generator, dtype=torch.float32)
            right_matrix = torch.randn((rank, column_count), generator=generator, dtype=torch.float32)

        delta = torch.matmul(left_matrix, right_matrix) * scale_value
        delta = delta.to(device=tensor.device, dtype=tensor.dtype).reshape(tensor.shape)
        state_dictionary[tensor_name] = tensor + delta
        edited_count += 1

    if edited_count == 0:
        raise WeightProgramError("low_rank_add matched no tensor with at least two dimensions")
    return notes


def _apply_prune(
    operation: dict,
    state_dictionary: dict,
    matching_names: list[str],
) -> dict:
    """Apply magnitude or structured pruning to matching tensors.

    Args:
        operation (dict): Operation dictionary.
        state_dictionary (dict): Working state dictionary modified in place.
        matching_names (list[str]): Matching floating tensor names.

    Returns:
        dict: Operation notes.

    Raises:
        WeightProgramError: If a structured dimension is invalid for a tensor.
    """
    fraction = float(operation["fraction"])
    dimension = operation.get("dimension")
    notes: dict = {}

    for tensor_name in matching_names:
        tensor = state_dictionary[tensor_name]
        if dimension is None:
            element_count = int(tensor.numel())
            remove_count = min(element_count, max(1, int(round(fraction * element_count))))
            flat_absolute = tensor.detach().abs().reshape(-1)
            smallest_indices = torch.topk(flat_absolute, remove_count, largest=False).indices
            edited = tensor.detach().clone().reshape(-1)
            edited[smallest_indices] = 0
            state_dictionary[tensor_name] = edited.reshape(tensor.shape)
        else:
            if tensor.ndim <= int(dimension):
                raise WeightProgramError(
                    f'Tensor "{tensor_name}" has rank {tensor.ndim}; cannot prune dimension {dimension}'
                )
            selected_dimension = int(dimension)
            other_dimensions = tuple(index for index in range(tensor.ndim) if index != selected_dimension)
            norms = torch.linalg.vector_norm(tensor.detach().float(), dim=other_dimensions)
            size = int(norms.shape[0])
            remove_count = min(size, max(1, int(round(fraction * size))))
            smallest_indices = torch.topk(norms, remove_count, largest=False).indices
            edited = tensor.detach().clone()
            edited.index_fill_(selected_dimension, smallest_indices.to(edited.device), 0.0)
            state_dictionary[tensor_name] = edited
        # end if
    # end for

    return notes


def _load_source_for_operation(operation: dict, context: dict) -> dict:
    """Load the source state dictionary selected by a source operation.

    Args:
        operation (dict): Operation dictionary.
        context (dict): Execution context with part name, program directory, and cache.

    Returns:
        dict: Source state dictionary.
    """
    source_model = str(operation["source_model"])
    source_part = str(operation.get("source_part") or context["part_name"])
    weight_type = str(operation.get("source_weight_type") or defaults.WEIGHT_TYPE_AUTO).strip().lower()
    base_directory = context.get("program_directory")
    cache = context.setdefault("source_cache", {})
    cache_key = (source_model, source_part, weight_type, str(base_directory))
    if cache_key not in cache:
        cache[cache_key] = model_state.load_source_state(
            source_model,
            source_part,
            weight_type,
            base_directory,
        )
    result = cache[cache_key]
    return result


def _apply_source_operation(
    operation: dict,
    state_dictionary: dict,
    base_state_dictionary: dict,
    context: dict,
    operation_name: str,
    matching_names: list[str],
) -> dict:
    """Apply a task-vector, interpolation, or copy operation.

    Args:
        operation (dict): Operation dictionary.
        state_dictionary (dict): Working state dictionary modified in place.
        base_state_dictionary (dict): Base state dictionary of the same slot.
        context (dict): Execution context.
        operation_name (str): Operation name.
        matching_names (list[str]): Matching floating tensor names.

    Returns:
        dict: Operation notes with skipped source names.

    Raises:
        WeightProgramError: If no source tensor matches the selected target tensors.
    """
    notes: dict = {"missing_source_names": [], "shape_mismatch_names": []}

    if operation_name == "copy" and ("source_model" not in operation or operation.get("source_model") is None):
        source_state = base_state_dictionary
    elif operation_name == "copy":
        source_state = _load_source_for_operation(operation, context)
    else:
        source_state = _load_source_for_operation(operation, context)

    if operation_name == "copy":
        source_pattern = compile_parameter_pattern(str(operation["source_params"]))
        source_names = sorted(
            str(name)
            for name, value in source_state.items()
            if isinstance(value, torch.Tensor) and value.is_floating_point() and source_pattern.search(str(name))
        )
        if len(source_names) == 0:
            raise WeightProgramError(f'copy pattern "{operation["source_params"]}" matched no source tensor')

        for tensor_name in matching_names:
            target_tensor = state_dictionary[tensor_name]
            chosen_name = None
            for candidate_name in source_names:
                candidate_tensor = source_state[candidate_name]
                if tuple(candidate_tensor.shape) == tuple(target_tensor.shape):
                    chosen_name = candidate_name
                    break
            if chosen_name is None:
                notes["shape_mismatch_names"].append(tensor_name)
                continue
            source_tensor = source_state[chosen_name]
            state_dictionary[tensor_name] = source_tensor.detach().to(
                device=target_tensor.device,
                dtype=target_tensor.dtype,
            )
        if len(notes["shape_mismatch_names"]) == len(matching_names):
            raise WeightProgramError("copy found no same-shape source tensor for the selected targets")
        return notes

    edited_count = 0
    for tensor_name in matching_names:
        source_tensor = source_state.get(tensor_name)
        current_tensor = state_dictionary[tensor_name]

        if not isinstance(source_tensor, torch.Tensor):
            notes["missing_source_names"].append(tensor_name)
            continue
        if tuple(source_tensor.shape) != tuple(current_tensor.shape):
            notes["shape_mismatch_names"].append(tensor_name)
            continue

        converted_source = source_tensor.detach().to(device=current_tensor.device, dtype=current_tensor.dtype)
        if operation_name == "task_vector":
            base_tensor = base_state_dictionary.get(tensor_name)
            if not isinstance(base_tensor, torch.Tensor):
                notes["missing_source_names"].append(tensor_name)
                continue
            delta = converted_source.float() - base_tensor.detach().to(device=current_tensor.device).float()
            factor = float(operation["factor"])
            edited = current_tensor.float() + factor * delta
            state_dictionary[tensor_name] = edited.to(dtype=current_tensor.dtype)
        elif operation_name == "interpolate":
            alpha = float(operation["alpha"])
            edited = current_tensor.float() * (1.0 - alpha) + converted_source.float() * alpha
            state_dictionary[tensor_name] = edited.to(dtype=current_tensor.dtype)
        else:
            raise WeightProgramError(f"Unsupported source operation: {operation_name}")
        edited_count += 1
    # end for

    if edited_count == 0:
        raise WeightProgramError(
            f'Operation "{operation_name}" found no matching source tensors with compatible shapes'
        )
    return notes


def apply_operation(
    operation: dict,
    state_dictionary: dict,
    base_state_dictionary: dict,
    context: dict,
    matching_names: typing.Union[list[str], None] = None,
) -> dict:
    """Apply one verified weight-space operation to a working state dictionary.

    Args:
        operation (dict): Verified operation dictionary.
        state_dictionary (dict): Working state dictionary modified in place.
        base_state_dictionary (dict): Base state dictionary of the same slot.
        context (dict): Execution context with part name, program directory, and source cache.
        matching_names (list[str] | None): Optional precomputed floating matching names.

    Returns:
        dict: Operation notes with skipped non-floating names and source notes.
    """
    operation_name = str(operation["op"])
    if matching_names is None:
        floating_names, _ = find_matching_names(state_dictionary, str(operation["params"]))
    else:
        floating_names = list(matching_names)
    _, skipped_names = find_matching_names(state_dictionary, str(operation["params"]))
    allow_empty = bool(operation.get("allow_empty", False))

    if len(floating_names) == 0 and not allow_empty:
        raise WeightProgramError(f'Operation "{operation_name}" selector matched no editable floating tensor')

    notes: dict = {"skipped_non_floating_names": skipped_names}

    if len(floating_names) == 0:
        return notes

    if operation_name in _SLICE_OPERATIONS:
        operation_notes = _apply_elementwise_operation(
            operation,
            state_dictionary,
            base_state_dictionary,
            int(context["operation_index"]),
            operation_name,
            floating_names,
        )
    elif operation_name == "low_rank_add":
        operation_notes = _apply_low_rank_add(
            operation,
            state_dictionary,
            int(context["operation_index"]),
            floating_names,
        )
    elif operation_name == "prune":
        operation_notes = _apply_prune(operation, state_dictionary, floating_names)
    elif operation_name in _SOURCE_OPERATIONS:
        operation_notes = _apply_source_operation(
            operation,
            state_dictionary,
            base_state_dictionary,
            context,
            operation_name,
            floating_names,
        )
    else:
        raise WeightProgramError(f"Unsupported operation: {operation_name}")
    # end if

    notes.update(operation_notes)
    notes["edited_names"] = floating_names
    return notes
