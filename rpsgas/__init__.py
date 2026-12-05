"""steric-rps-gas: rock-paper-scissors reactive hard-disk gas with
species-specific steric requirements.

Modules
-------
theory     mean-field rates, steric factors, conserved quantity, extinction theory
edmd       exact event-driven hard-disk simulation with orientations
gillespie  exact well-mixed stochastic reference model
analysis   helpers for ensembles and statistics
"""
from . import theory, gillespie, edmd, analysis  # noqa: F401
from .edmd import Gas, GasConfig  # noqa: F401

__version__ = "1.0.0"
