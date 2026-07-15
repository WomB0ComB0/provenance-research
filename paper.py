#!/usr/bin/env python3
"""CLI shim for `python paper.py ...`.

Thin entry point; the implementation lives in research_agent.paper.
Equivalent: `python -m research_agent.paper`.
"""

import runpy

runpy.run_module("research_agent.paper", run_name="__main__", alter_sys=True)
