"""`constant` signal: every value is the configured one."""

import numpy as np

from fimi_interprt_agent.signals.base import SignalFactory


def test_constant_signal_repeats_its_value():
    signal = SignalFactory.from_config({"kind": "constant", "value": 2.5})

    values = signal.sample(3, rng=np.random.default_rng(0))

    assert values.tolist() == [2.5, 2.5, 2.5]
