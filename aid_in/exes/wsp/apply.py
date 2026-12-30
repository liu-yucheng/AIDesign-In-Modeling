""" "aid-in wsp apply" command executable.

Child command of "aid-in wsp".
Can be launched directly.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import argparse
import copy
import json
import pathlib
import sys

from aid_in.libs.wsp import defaults, program
from aid_in.libs.wsp.errors import WeightProgramError

argument_list = None
"""Consumable copy of the command arguments."""

brief_usage = "aid-in wsp apply <path-to-model> <path-to-program> <path-to-output-model>"
"""Brief usage."""


def run() -> None:
    """Run the executable as a command."""
    parser = argparse.ArgumentParser(
        prog="aid-in wsp apply",
        description="Apply a declarative weight-space program and save a programmed model folder.",
    )
    parser.add_argument("model", help="Path to a pre-trained model folder.")
    parser.add_argument("program", help="Path to a weight-space program JSON file.")
    parser.add_argument("output", help="Path to the output model folder.")
    parser.add_argument("--part", default=None, help="Model part name; defaults to denoiser or generator.")
    parser.add_argument(
        "--weight-type",
        default=None,
        choices=list(defaults.WEIGHT_TYPE_NAMES),
        help="Weight type override; defaults to the program value or auto.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output model folder.")
    arguments = parser.parse_args(argument_list)
    program_location = pathlib.Path(arguments.program)
    program_directory = program_location.resolve().parent if program_location.is_file() else pathlib.Path.cwd()

    try:
        report = program.apply_program_to_model(
            arguments.model,
            program_location if program_location.is_file() else arguments.program,
            arguments.output,
            part_name=arguments.part,
            weight_type=arguments.weight_type,
            overwrite=arguments.overwrite,
            program_directory=program_directory,
        )
    except WeightProgramError as program_error:
        error_payload = {"status": "error", "error": str(program_error), "report": program_error.report}
        print(json.dumps(error_payload, indent=2, ensure_ascii=False, default=str), file=sys.stderr)
        sys.exit(1)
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
