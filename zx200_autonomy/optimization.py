"""Exact throughput maximization over a finite set of feasible alternatives."""
from dataclasses import dataclass
import math
from typing import Callable, Iterable, TypeVar

T = TypeVar('T')


@dataclass(frozen=True)
class Estimate:
    gain: float
    seconds: float

    @property
    def per_minute(self):
        return 60 * self.gain / self.seconds


def maximize_throughput(candidates: Iterable[T], evaluate: Callable[[T], Estimate | None]):
    """Return (candidate, estimate), or None. An evaluator returns None for infeasibility.

    Prefer higher gain, then shorter duration, at equal throughput. Preserve
    enumeration order at exact ties. The optimum is for the supplied estimates.
    """
    best = None
    best_key = None
    for candidate in candidates:
        value = evaluate(candidate)
        if value is None:
            continue
        if not (math.isfinite(value.gain) and value.gain >= 0
                and math.isfinite(value.seconds) and value.seconds > 0):
            raise ValueError('Expected nonnegative finite gain and positive finite duration')
        key = (value.per_minute, value.gain, -value.seconds)
        if best_key is None or key > best_key:
            best, best_key = (candidate, value), key
    return best
