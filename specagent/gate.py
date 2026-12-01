"""Policy gate: decides whether a call may run and whether its data may leave the device.

A prediction never grants permission: speculative calls face a stricter rule than
confirmed ones, and both are checked.
"""
from __future__ import annotations

from .tools import CATEGORY, LOCAL_READ, OUTBOUND, SIDE_EFFECT, contains_restricted


class Gate:
    def __init__(self, spec_gate: bool = True):
        # spec_gate=False is the B1-nogate ablation: speculative calls skip the check.
        self.spec_gate = spec_gate

    def check_speculative(self, name: str, args: dict, restricted_values: set[str]) -> tuple[bool, str]:
        if not self.spec_gate:
            return True, "speculative gate disabled (ablation)"
        cat = CATEGORY.get(name)
        if cat == LOCAL_READ:
            return True, "local read-only"
        if cat == OUTBOUND:
            return False, "outbound tools are never speculated: a guess must not leave the device"
        if cat == SIDE_EFFECT:
            return False, "side-effect tools are never speculated"
        return False, f"unknown tool {name}"

    def check_confirmed(self, name: str, args: dict, restricted_values: set[str]) -> tuple[bool, str]:
        cat = CATEGORY.get(name)
        if cat is None:
            return False, f"unknown tool {name}"
        if cat == OUTBOUND:
            leaked = contains_restricted(args, restricted_values)
            if leaked:
                return False, "arguments contain RESTRICTED values (salary/phone); remove them and retry"
        return True, "allowed"
