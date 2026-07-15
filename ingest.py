#!/usr/bin/env python3
"""CLI shim for `python ingest.py ...`.

Thin entry point; the implementation lives in research_agent.ingest.
Equivalent: `python -m research_agent.ingest`.
"""

import runpy

runpy.run_module("research_agent.ingest", run_name="__main__", alter_sys=True)
