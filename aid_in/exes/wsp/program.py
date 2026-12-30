""" "aid-in wsp program" command executable.

Child command of "aid-in wsp".
Can be launched directly.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import argparse
import copy
import json
import sys

from aid_in.libs.wsp import agent, defaults, language_model
from aid_in.libs.wsp.errors import WeightProgramError

argument_list = None
"""Consumable copy of the command arguments."""

brief_usage = "aid-in wsp program <path-to-model> <instruction> <path-to-output-model>"
"""Brief usage."""


def run() -> None:
    """Run the executable as a command."""
    parser = argparse.ArgumentParser(
        prog="aid-in wsp program",
        description="Run a closed-loop language model agent that directly programs model weights.",
    )
    parser.add_argument("model", help="Path to a pre-trained model folder.")
    parser.add_argument("instruction", help="Natural-language editing instruction, or - to read standard input.")
    parser.add_argument("output", help="Path to the output model folder.")
    parser.add_argument("--part", default=None, help="Model part name; defaults to denoiser or generator.")
    parser.add_argument(
        "--weight-type",
        default=defaults.DEFAULT_WEIGHT_TYPE,
        choices=list(defaults.WEIGHT_TYPE_NAMES),
        help="Weight type to edit.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=defaults.DEFAULT_MAX_ITERATION_COUNT,
        help="Maximum planner iteration count.",
    )
    parser.add_argument(
        "--evaluate",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Generate fixed-noise samples as closed-loop feedback after each accepted edit.",
    )
    parser.add_argument("--sample-count", type=int, default=4, help="Evaluation sample count.")
    parser.add_argument("--steps", type=int, default=None, help="Optional evaluation sampling step count.")
    parser.add_argument("--seed", type=int, default=0, help="Evaluation random seed.")
    parser.add_argument(
        "--max-tensors",
        type=int,
        default=defaults.DEFAULT_MAX_TENSOR_COUNT,
        help="Maximum detailed tensor catalog entries in the prompt.",
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="Language model sampling temperature.")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Evaluation device name.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output model folder.")
    arguments = parser.parse_args(argument_list)
    instruction_text = arguments.instruction
    if instruction_text == "-":
        instruction_text = sys.stdin.read()

    try:
        configuration = language_model.load_language_model_configuration()
        planner = language_model.LanguageModelPlanner(configuration, temperature=arguments.temperature)
        report = agent.run_language_model_agent(
            arguments.model,
            instruction_text,
            arguments.output,
            part_name=arguments.part,
            weight_type=arguments.weight_type,
            max_iterations=arguments.max_iterations,
            evaluate=arguments.evaluate,
            sample_count=arguments.sample_count,
            sampling_steps=arguments.steps,
            seed=arguments.seed,
            max_tensor_count=arguments.max_tensors,
            overwrite=arguments.overwrite,
            planner=planner,
            device_name=arguments.device,
        )
    except WeightProgramError as program_error:
        error_payload = {"status": "error", "error": str(program_error), "report": program_error.report}
        print(json.dumps(error_payload, indent=2, ensure_ascii=False, default=str), file=sys.stderr)
        sys.exit(1)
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
