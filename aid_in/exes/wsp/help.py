""" "aid-in wsp help" command executable.

Child command of "aid-in wsp".
Can be launched directly.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import copy
import pydoc
import sys

argument_list = None
"""Consumable copy of the command arguments."""

brief_usage = "aid-in wsp help"
"""Brief usage."""

usage = rf"""

Usage: {brief_usage}
Help: aid-in wsp help

""".strip()
"""Usage."""

info = r"""

Usage: aid-in wsp <command> ...
==== Commands ====
help:
    When:   You need help info. For example, now.
    How-to: aid-in wsp help
info:
    When:   You need package info.
    How-to: aid-in wsp info
schema:
    When:   You need the weight-space operation reference and example program.
    How-to: aid-in wsp schema
inspect:
    When:   You need to read the architecture, tensor catalog, and weight statistics of a model.
    How-to: aid-in wsp inspect <path-to-model> [--part PART] [--weight-type TYPE] [--max-tensors N]
            [--output PATH]
apply:
    When:   You need to apply a declarative weight-space program to a pre-trained model.
    How-to: aid-in wsp apply <path-to-model> <path-to-program> <path-to-output-model> [--part PART]
            [--weight-type TYPE] [--overwrite]
    Notes:
        The output is a new model folder with the programmed weights and the program provenance files.
        The source model folder is not changed.
program:
    When:   You want a language model agent to propose and apply a weight-space program from an instruction.
    How-to: aid-in wsp program <path-to-model> <instruction> <path-to-output-model> [--part PART]
            [--weight-type TYPE] [--max-iterations N] [--evaluate] [--sample-count N] [--steps N]
            [--seed N] [--max-tensors N] [--temperature N] [--device NAME] [--overwrite]
    Notes:
        The language model uses an OpenAI-compatible chat completion endpoint.
        Set AID_IN_WSP_LLM_API_KEY, AID_IN_WSP_LLM_BASE_URL, and AID_IN_WSP_LLM_MODEL as needed.
        Use --evaluate to generate fixed-noise samples as closed-loop feedback.
evaluate:
    When:   You need to compare fixed-noise generated samples of a base model and an edited model.
    How-to: aid-in wsp evaluate <path-to-base-model> <path-to-edited-model> [--part PART]
            [--sample-count N] [--steps N] [--seed N] [--output PATH] [--device NAME]
diff:
    When:   You need to inspect the tensor-level weight differences between two model folders.
    How-to: aid-in wsp diff <path-to-base-model> <path-to-edited-model> [--part PART]
            [--weight-type TYPE] [--max-tensors N]

""".strip()
"""Primary information to display."""


def run() -> None:
    """Run the executable as a command."""
    argument_count = len(argument_list)

    if argument_count == 0:
        pydoc.pager(info)
        sys.exit(0)
    else:
        print(f'"{brief_usage}" gets too many arguments; expects 0', file=sys.stderr)
        sys.exit(1)


def main() -> None:
    """Start the executable."""
    global argument_list

    argument_list = copy.deepcopy(sys.argv)
    argument_list.pop(0)
    run()


if __name__ == "__main__":
    main()
