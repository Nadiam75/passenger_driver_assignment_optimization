"""
Ride assignment optimization package.

Expose `run_assignment` to load data, solve, and optionally visualize.
"""

from .solver import run_assignment

__all__ = ["run_assignment"]
