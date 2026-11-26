"""Potential actions. The action is a runtime object, not a
compile-time flag."""

from pigs.action.base import Action
from pigs.action.extrapolated import ExtrapolatedAction
from pigs.action.primitive import PrimitiveAction

__all__ = ["Action", "ExtrapolatedAction", "PrimitiveAction"]
