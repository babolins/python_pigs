"""Potential actions. The action is a runtime object (the legacy code used a
compile-time flag, A4). See ARCHITECTURE.md §6.2."""

from pigs.action.base import Action, ActionKernels
from pigs.action.extrapolated import ExtrapolatedAction
from pigs.action.primitive import PrimitiveAction

__all__ = ["Action", "ActionKernels", "ExtrapolatedAction", "PrimitiveAction"]
