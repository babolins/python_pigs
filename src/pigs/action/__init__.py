"""Potential actions. The action is a runtime object, not a
compile-time flag."""

from pigs.action.base import Action, ActionKernels
from pigs.action.extrapolated import ExtrapolatedAction
from pigs.action.primitive import PrimitiveAction

__all__ = ["Action", "ActionKernels", "ExtrapolatedAction", "PrimitiveAction"]
