# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Puente Dynamics — elementary cellular automata research laboratory."""

__version__ = "0.1.0.dev0"

from puente_dynamics.rules import apply_rule_bits, neighborhood_code, rule_table

__all__ = [
    "__version__",
    "apply_rule_bits",
    "neighborhood_code",
    "rule_table",
]

# Submodules: cpu_oracle, cpu_bitpack, lop3, cli
