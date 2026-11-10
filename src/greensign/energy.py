"""Energy and carbon measurement.

Each reading carries up to four numbers, because no single one is right everywhere:
  * kwh / method        CodeCarbon ("codecarbon"), or time x 15 W ("time_x_tdp") if it fails.
                        On machines without power counters CodeCarbon estimates from
                        the chip's rated power, which overstates cloud VMs badly.
  * cpu_seconds         process CPU time over all threads: the work done, machine-neutral.
  * kwh_cpu_time        cpu_seconds x the chip's rated watts per hardware thread
                        (only for chips in hardware.KNOWN_CHIPS, else None).
  * rapl_kwh_net        measured CPU package energy minus idle power (Linux RAPL
                        only, else None). This is the only *measured* number.
Very short operations are below CodeCarbon's sampling resolution, so inference
energy is measured over many repeated calls and divided (see `measure_per_call`).
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass

# Bangladesh grid carbon intensity used only when CodeCarbon is unavailable.
# CodeCarbon's own offline figure for BGD is used whenever it runs.
FALLBACK_KG_PER_KWH = 0.69
FALLBACK_CPU_WATTS = 15.0


@dataclass
class EnergyReading:
    seconds: float
    kwh: float
    kg_co2e: float
    method: str
    country: str = "BGD"
    cpu_seconds: float | None = None
    kwh_cpu_time: float | None = None
    rapl_kwh_gross: float | None = None
    rapl_kwh_net: float | None = None
    idle_watts: float | None = None
    psys_kwh_gross: float | None = None
    psys_kwh_net: float | None = None
    psys_idle_watts: float | None = None

    def as_dict(self) -> dict:
        return asdict(self)


class EnergyMeter:
    """`watts_per_thread` enables the CPU-time estimate; `rapl` (a hardware.Rapl with
    readable counters) and `idle_watts` enable the measured RAPL figure."""

    def __init__(self, country_iso: str = "BGD", use_codecarbon: bool = True,
                 watts_per_thread: float | None = None, rapl=None, idle_watts: float | None = None,
                 psys=None, psys_idle_watts: float | None = None):
        self.country = country_iso
        self.use_codecarbon = use_codecarbon
        self.watts_per_thread = watts_per_thread
        self.rapl = rapl if rapl is not None and rapl.available else None
        self.idle_watts = idle_watts
        self.psys = psys if psys is not None and psys.available else None
        self.psys_idle_watts = psys_idle_watts
        self.last: EnergyReading | None = None

    def _tracker(self):
        if not self.use_codecarbon:
            return None
        try:
            from codecarbon import OfflineEmissionsTracker
            logging.getLogger("codecarbon").setLevel(logging.ERROR)
            return OfflineEmissionsTracker(
                country_iso_code=self.country, measure_power_secs=1, save_to_file=False,
                log_level="error", tracking_mode="process")
        except Exception:  # noqa: BLE001 - any failure falls back to the time estimate
            return None

    @contextmanager
    def measure(self):
        tracker = self._tracker()
        started = False
        if tracker is not None:
            try:
                tracker.start()
                started = True
            except Exception:  # noqa: BLE001
                started = False
        cpu0 = _process_cpu_seconds()
        r0 = self.rapl.read_uj() if self.rapl else None
        p0 = self.psys.read_uj() if self.psys else None
        t0 = time.perf_counter()
        try:
            yield self
        finally:
            dt = time.perf_counter() - t0
            cpu_s = _process_cpu_seconds() - cpu0
            rapl_gross = self.rapl.joules_between(r0, self.rapl.read_uj()) / 3.6e6 if self.rapl else None
            psys_gross = self.psys.joules_between(p0, self.psys.read_uj()) / 3.6e6 if self.psys else None
            reading = None
            if started:
                try:
                    tracker.stop()
                    d = tracker.final_emissions_data
                    reading = EnergyReading(dt, float(d.energy_consumed), float(d.emissions),
                                            "codecarbon", self.country)
                except Exception:  # noqa: BLE001
                    reading = None
            if reading is None:
                kwh = dt * FALLBACK_CPU_WATTS / 3.6e6
                reading = EnergyReading(dt, kwh, kwh * FALLBACK_KG_PER_KWH, "time_x_tdp", self.country)
            reading.cpu_seconds = cpu_s
            if self.watts_per_thread:
                reading.kwh_cpu_time = cpu_s * self.watts_per_thread / 3.6e6
            if rapl_gross is not None:
                reading.rapl_kwh_gross = rapl_gross
                if self.idle_watts is not None:
                    reading.idle_watts = self.idle_watts
                    reading.rapl_kwh_net = max(0.0, rapl_gross - self.idle_watts * dt / 3.6e6)
            if psys_gross is not None:
                reading.psys_kwh_gross = psys_gross
                if self.psys_idle_watts is not None:
                    reading.psys_idle_watts = self.psys_idle_watts
                    reading.psys_kwh_net = max(0.0, psys_gross - self.psys_idle_watts * dt / 3.6e6)
            self.last = reading


def _process_cpu_seconds() -> float:
    """User + system CPU time of this process, summed over all its threads."""
    t = os.times()
    return t.user + t.system


def measure_per_call(meter: EnergyMeter, fn, n_items: int, min_seconds: float = 3.0) -> dict:
    """Repeat `fn()` (which processes `n_items` items) for >= min_seconds; report per 1,000 items."""
    fn()  # warm-up, not measured
    calls = 0
    with meter.measure():
        t0 = time.perf_counter()
        while calls == 0 or time.perf_counter() - t0 < min_seconds:
            fn()
            calls += 1
    r = meter.last
    items = calls * n_items
    per = lambda v: None if v is None else v / items * 1000  # noqa: E731
    return {"kwh_per_1k": per(r.kwh), "kg_co2e_per_1k": per(r.kg_co2e),
            "ms_per_item": r.seconds / items * 1000, "items_measured": items, "method": r.method,
            "cpu_seconds_per_1k": per(r.cpu_seconds), "kwh_cpu_time_per_1k": per(r.kwh_cpu_time),
            "rapl_kwh_net_per_1k": per(r.rapl_kwh_net), "psys_kwh_net_per_1k": per(r.psys_kwh_net)}
