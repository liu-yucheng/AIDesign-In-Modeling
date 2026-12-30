""" "aid-in wsp diff" command executable.

Child command of "aid-in wsp".
Can be launched directly.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import argparse
import copy
import json
import sys

from aid_in.libs.wsp import comparison, defaults

argument_list = None
"""Consumable copy of the command arguments."""

brief_usage = "aid-in wsp diff <path-to-base-model> <path-to-edited-model>"
"""Brief usage."""


def run() -> None:
    """Run the executable as a command."""
    parser = argparse.ArgumentParser(
        prog="aid-in wsp diff",
        description="Compare tensor-level weights between two model folders.",
    )
    parser.add_argument("base_model", help="Path to the base model folder.")
    parser.add_argument("edited_model", help="Path to the edited model folder.")
    parser.add_argument("--part", default=None, help="Model part name; defaults to denoiser or generator.")
    parser.add_argument(
        "--weight-type",
        default=defaults.DEFAULT_WEIGHT_TYPE,
        choices=list(defaults.WEIGHT_TYPE_NAMES),
        help="Weight type name.",
    )
    parser.add_argument("--max-tensors", type=int, default=20, help="Maximum detailed per-tensor entries.")
    arguments = parser.parse_args(argument_list)

    try:
        report = comparison.compare_models(
            arguments.base_model,
            arguments.edited_model,
            part_name=arguments.part,
            weight_type=arguments.weight_type,
            max_tensor_count=arguments.max_tensors,
        )
    except (OSError, ValueError) as command_error:
        print(str(command_error), file=sys.stderr)
        sys.exit(1)

    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    sys.exit(0)


def main() -> None:
    """Start the executable."""
    global argument_list

    argument_list = copy.deepcopy(sys.argv)
    argument_list.pop(0)
    run()


if __name__ == "__main__":
    main()
