#!/usr/bin/env python3
"""CLI shim for `python verify.py ...`.

Thin entry point; the implementation lives in research_agent.verify.
Equivalent: `python -m research_agent.verify`.
"""

import runpy

runpy.run_module("research_agent.verify", run_name="__main__", alter_sys=True)
