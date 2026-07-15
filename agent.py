#!/usr/bin/env python3
"""CLI shim for `python agent.py ...`.

Thin entry point; the implementation lives in research_agent.agent.
Equivalent: `python -m research_agent.agent`.
"""

import runpy

runpy.run_module("research_agent.agent", run_name="__main__", alter_sys=True)
