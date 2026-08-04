"""Runtime control for fabricated hands.

Submodules are imported explicitly so that the serial dependency is only
required when actually talking to hardware::

    from hand_control.feetech import FeetechBus       # needs pyserial
    from hand_control.hand import HandController      # needs pyserial

The design-side actuator registry lives in :mod:`script.motors` and has no
hardware dependencies.
"""

__all__ = ["feetech", "hand", "cli"]
