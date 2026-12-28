"""Headless CLI controller package."""

from post_optimizer.controllers.cli.formatting import (
    configure_utf8_streams,
    emit_debug_output,
    print_json,
)
from post_optimizer.controllers.cli.parser import build_parser

__all__ = [
    "build_parser",
    "configure_utf8_streams",
    "emit_debug_output",
    "print_json",
]
