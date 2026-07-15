#!/usr/bin/env python3
"""CLI shim for `python swarm.py ...`.

Thin entry point; the implementation lives in research_agent.swarm.
Equivalent: `python -m research_agent.swarm`.
"""

import runpy

runpy.run_module("research_agent.swarm", run_name="__main__", alter_sys=True)
