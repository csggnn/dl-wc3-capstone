"""Pause heavy work while the machine is hot."""

import pathlib
import time

PAUSE, RESUME = 88.0, 83.0
# Seconds after which a temperature just below PAUSE also ends the pause.
PATIENCE = 15.0


def temperature() -> float:
    """Highest temperature in °C of the ACPI and CPU package sensors. 0 without sensors."""
    best = 0.0
    for z in pathlib.Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            if (z / "type").read_text().strip() in ("acpitz", "TCPU", "x86_pkg_temp"):
                best = max(best, int((z / "temp").read_text()) / 1000)
        except OSError:
            continue
    return best


def cool_down() -> None:
    """Sleep while the machine is hot.

    A temperature above PAUSE starts the pause. The pause ends below RESUME, or 1 °C below PAUSE
    after PATIENCE seconds.
    """
    if temperature() <= PAUSE:
        return
    start = time.monotonic()
    while (now := temperature()) > RESUME:
        if now < PAUSE - 1 and time.monotonic() - start > PATIENCE:
            return
        time.sleep(1)
