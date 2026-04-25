"""Energy profiling via CodeCarbon.

Joule values are estimates derived from CodeCarbon's software-based power measurement.
Accuracy depends on hardware RAPL/NVML availability.
Do not treat as laboratory-grade measurements.
"""

from codecarbon import EmissionsTracker, OfflineEmissionsTracker


class EnergyProfiler:
    """Context manager wrapping CodeCarbon EmissionsTracker."""

    def __init__(self):
        self._energy_kwh = 0.0
        self._tracker = None

    def __enter__(self):
        try:
            self._tracker = OfflineEmissionsTracker(
                country_iso_code="USA",
                log_level="error",
                save_to_file=False,
            )
            self._tracker.start()
        except Exception:
            self._tracker = None
        return self

    def __exit__(self, *args):
        if self._tracker is not None:
            try:
                self._tracker.stop()
                emissions_data = self._tracker.final_emissions_data
                if emissions_data is not None:
                    self._energy_kwh = emissions_data.energy_consumed
            except Exception:
                pass

    @property
    def energy_kwh(self):
        return self._energy_kwh

    @property
    def energy_joules(self):
        return self._energy_kwh * 3_600_000
