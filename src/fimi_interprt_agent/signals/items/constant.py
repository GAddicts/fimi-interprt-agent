"""`constant` signal: one value repeated, a baseline without randomness."""

import numpy as np
from attrs import define
from numpy.typing import NDArray

from fimi_interprt_agent.signals.base import Signal, SignalConfig, SignalFactory


class ConstantSignalConfig(SignalConfig):
    """Settings of the `constant` signal."""

    value: float = 0.0


@SignalFactory.register("constant")  # Outermost: attrs replaces the class below it.
@define
class ConstantSignal(Signal[ConstantSignalConfig]):
    """Signal that repeats one value."""

    def sample(self, n: int, *, rng: np.random.Generator) -> NDArray[np.float64]:
        return np.full(n, self.config.value)
