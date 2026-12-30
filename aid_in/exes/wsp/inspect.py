""" "aid-in wsp inspect" command executable.

Child command of "aid-in wsp".
Can be launched directly.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import argparse
import copy
import json
import sys

from aid_in.libs.wsp import defaults, inspection, program

argument_list = None
"""Consumable copy of the command arguments."""

brief_usage = "aid-in wsp inspect <path-to-model>"
"""Brief usage."""


def run() -> None:
    """Run the executable as a command."""
    parser = argparse.ArgumentParser(
        prog=brief_usage,
        description="Inspect model architecture, tensor catalog, and weight statistics.",
    )
    parser.add_argument("model", help="Path to a pre-trained model folder.")
    parser.add_argument("--part", default=None, help="Model part name; defaults to denoiser or generator.")
    parser.add_argument(
        "--weight-type",
        default=defaults.DEFAULT_WEIGHT_TYPE,
        choices=list(defaults.WEIGHT_TYPE_NAMES),
        help="Weight type used for tensor statistics.",
    )
    parser.add_argument("--max-tensors", type=int, default=None, help="Maximum detailed tensor entries.")
    parser.add_argument("--output", default=None, help="Optional JSON output file path.")
    arguments = parser.parse_args(argument_list)

    try:
        summary = inspection.build_model_summary(
            arguments.model,
            arguments.part,
            arguments.weight_type,
            arguments.max_tensors,
        )
    except (OSError, ValueError) as command_error:
        print(str(command_error), file=sys.stderr)
        sys.exit(1)

    if arguments.output is not None:
        program.save_json_file(summary, arguments.output)
        print(json.dumps({"output_file": str(arguments.output)}, indent=2, ensure_ascii=False))
    else:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    sys.exit(0)


def main() -> None:
    """Start the executable."""
    global argument_list

    argument_list = copy.deepcopy(sys.argv)
    argument_list.pop(0)
    run()


if __name__ == "__main__":
    main()
