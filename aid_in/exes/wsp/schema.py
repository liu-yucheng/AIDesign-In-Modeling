""" "aid-in wsp schema" command executable.

Child command of "aid-in wsp".
Can be launched directly.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import argparse
import copy
import json
import sys

from aid_in.libs.wsp import operations

argument_list = None
"""Consumable copy of the command arguments."""

brief_usage = "aid-in wsp schema"
"""Brief usage."""


def run() -> None:
    """Run the executable as a command."""
    parser = argparse.ArgumentParser(prog=brief_usage, description="Print the weight-space program schema.")
    parser.parse_args(argument_list)
    schema = operations.get_operation_schema()
    print(json.dumps(schema, indent=2, ensure_ascii=False))
    sys.exit(0)


def main() -> None:
    """Start the executable."""
    global argument_list

    argument_list = copy.deepcopy(sys.argv)
    argument_list.pop(0)
    run()


if __name__ == "__main__":
    main()
