""" "aid-in wsp evaluate" command executable.

Child command of "aid-in wsp".
Can be launched directly.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import argparse
import copy
import json
import sys

from aid_in.libs.wsp import evaluation

argument_list = None
"""Consumable copy of the command arguments."""

brief_usage = "aid-in wsp evaluate <path-to-base-model> <path-to-edited-model>"
"""Brief usage."""


def run() -> None:
    """Run the executable as a command."""
    parser = argparse.ArgumentParser(
        prog="aid-in wsp evaluate",
        description="Compare fixed-noise generated samples of a base model and an edited model.",
    )
    parser.add_argument("base_model", help="Path to the base model folder.")
    parser.add_argument("edited_model", help="Path to the edited model folder.")
    parser.add_argument("--part", default=None, help="Model part name; defaults to denoiser or generator.")
    parser.add_argument("--sample-count", type=int, default=4, help="Generated sample count.")
    parser.add_argument("--steps", type=int, default=None, help="Optional sampling step count override.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--output", default=None, help="Optional folder for preview images.")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Execution device name.",
    )
    arguments = parser.parse_args(argument_list)

    try:
        report = evaluation.evaluate_models(
            arguments.base_model,
            arguments.edited_model,
            part_name=arguments.part,
            sample_count=arguments.sample_count,
            sampling_steps=arguments.steps,
            seed=arguments.seed,
            output_folder=arguments.output,
            device_name=arguments.device,
        )
    except (OSError, ValueError, RuntimeError) as command_error:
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
