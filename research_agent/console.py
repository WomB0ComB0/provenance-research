"""
Terminal styling for the CLI entry points.

The ANSI color codes, the per-event-kind color map, and the thread-safe streaming
printers were duplicated across agent.py, swarm.py, and paper.py. They live here
once instead. Dependency-free (standard SGR escapes); printing them on a non-ANSI
terminal is harmless.

Called by: agent.py, swarm.py, paper.py.
"""

from __future__ import annotations

import threading

# Standard SGR foreground colors + reset.
RESET = "\033[0m"
CYAN = "\033[36m"
YELLOW = "\033[33m"
MAGENTA = "\033[35m"
BLUE = "\033[34m"
GREEN = "\033[32m"
RED = "\033[31m"
DIM = "\033[90m"  # bright-black, for low-emphasis status lines

# Event kind → color, shared by the streaming orchestrators (worker/agent events).
KIND_COLOR = {
    "think": CYAN,
    "run_python": YELLOW,
    "search_literature": MAGENTA,
    "read_source": BLUE,
    "record": GREEN,
    "error": RED,
}

# One lock so interleaved output from parallel workers/sections stays line-atomic.
_PRINT_LOCK = threading.Lock()


def paint(color: str, text: str) -> str:
    """Wrap `text` in `color` + RESET (returns `text` unchanged if color is empty)."""
    return f"{color}{text}{RESET}" if color else text


def emit(agent_id: str, kind: str, text: str) -> None:
    """Print a colored, kind-prefixed agent event line, one terminal line per line of
    `text` (thread-safe). Suitable as an `on_event` callback for the swarm/paper loops.
    """
    color = KIND_COLOR.get(kind, "")
    with _PRINT_LOCK:
        for line in text.splitlines() or [""]:
            print(f"{color}[{agent_id}:{kind}]{RESET} {line}")


def log(text: str) -> None:
    """Print a dim status line (thread-safe)."""
    with _PRINT_LOCK:
        print(f"{DIM}{text}{RESET}")
