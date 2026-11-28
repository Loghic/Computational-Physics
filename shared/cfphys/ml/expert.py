"""A forward-chaining rule engine: the other half of lecture 10's "AI" heading.

An expert system stores knowledge as explicit IF-THEN rules and derives conclusions by
repeatedly firing whichever rules match the known facts. It learns nothing. Its appeal is
the opposite of a neural network's: every conclusion comes with the chain of rules that
produced it, so it can be audited, argued with and corrected one rule at a time.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Rule:
    """IF all of `conditions` hold THEN assert `conclusion`."""

    name: str
    conditions: tuple
    conclusion: str

    def fires(self, facts: dict) -> bool:
        return all(c(facts) for c in self.conditions)


def forward_chain(rules, facts: dict, max_passes: int = 50):
    """Fire every applicable rule until nothing new is derived.

    Returns (conclusions, trace). The trace is the point: it is the explanation, which is
    the one thing a trained network cannot produce.
    """
    derived: dict[str, str] = {}
    trace = []
    state = dict(facts)
    for _ in range(max_passes):
        fired_any = False
        for rule in rules:
            if rule.conclusion in derived:
                continue
            if rule.fires(state):
                derived[rule.conclusion] = rule.name
                state[rule.conclusion] = True
                trace.append((rule.name, rule.conclusion))
                fired_any = True
        if not fired_any:
            break
    return derived, trace
