"""Optional board or device power sampling during inference.

Supported sources:
* jetson:     on-board INA3221 monitors (Nano: total input power in mW;
              Xavier/Orin: first hwmon channel, voltage x current);
* nvidia-smi: GPU board power of a desktop/server NVIDIA GPU;
* rapl:       Intel/AMD CPU package energy counter (often needs root).

Readings are whole-board or whole-device power, so they include idle draw;
the benchmark therefore also records the idle power before each run.
"""

import glob
import shutil
import subprocess
import threading
import time


JETSON_POWER_FILES = (
    "/sys/bus/i2c/drivers/ina3221x/*/iio:device*/in_power0_input",
)
JETSON_HWMON_DIRS = ("/sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*",)
RAPL_ENERGY_FILE = "/sys/class/powercap/intel-rapl:0/energy_uj"


def _read_number(path):
    with open(path) as file:
        return float(file.read().strip())


def _jetson_reader():
    for pattern in JETSON_POWER_FILES:
        for path in sorted(glob.glob(pattern)):
            return lambda path=path: _read_number(path) / 1e3
    for pattern in JETSON_HWMON_DIRS:
        for directory in sorted(glob.glob(pattern)):
            voltage = directory + "/in1_input"
            current = directory + "/curr1_input"
            if glob.glob(voltage) and glob.glob(current):
                return lambda: _read_number(voltage) * _read_number(current) / 1e6
    return None


def _nvidia_smi_reader():
    if shutil.which("nvidia-smi") is None:
        return None
    command = [
        "nvidia-smi",
        "--query-gpu=power.draw",
        "--format=csv,noheader,nounits",
        "--id=0",
    ]

    def read():
        return float(subprocess.check_output(command).decode().strip().splitlines()[0])

    try:
        read()
    except (OSError, ValueError, subprocess.CalledProcessError):
        return None
    return read


class _RaplReader:
    """Convert the cumulative RAPL energy counter into average power."""

    def __init__(self):
        self.last = None

    def __call__(self):
        now = (time.perf_counter(), _read_number(RAPL_ENERGY_FILE))
        previous, self.last = self.last, now
        if previous is None or now[1] < previous[1]:
            return None
        return (now[1] - previous[1]) / 1e6 / (now[0] - previous[0])


def _rapl_reader():
    try:
        _read_number(RAPL_ENERGY_FILE)
    except (OSError, ValueError):
        return None
    return _RaplReader()


READERS = {
    "jetson": _jetson_reader,
    "nvidia-smi": _nvidia_smi_reader,
    "rapl": _rapl_reader,
}


def find_power_source(requested, device):
    """Return (source name, reader) or (None, None) if nothing is readable."""
    if requested == "none":
        return None, None
    if requested != "auto":
        reader = READERS[requested]()
        if reader is None:
            raise RuntimeError("Power source '{}' is not readable".format(requested))
        return requested, reader
    order = ["jetson"]
    order += ["nvidia-smi", "rapl"] if device.startswith("cuda") else ["rapl"]
    for name in order:
        reader = READERS[name]()
        if reader is not None:
            return name, reader
    return None, None


class PowerSampler:
    """Sample a power reader in a background thread."""

    def __init__(self, reader, interval_s=0.05):
        self.reader = reader
        self.interval_s = interval_s
        self.samples = []
        self._stop = threading.Event()
        self._thread = None

    def _run(self):
        while not self._stop.is_set():
            value = self.reader()
            if value is not None:
                self.samples.append(value)
            time.sleep(self.interval_s)

    def __enter__(self):
        self.samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc_info):
        self._stop.set()
        self._thread.join()

    def mean_watts(self):
        return sum(self.samples) / len(self.samples) if self.samples else None


def measure_idle_power(reader, seconds=2.0):
    with PowerSampler(reader) as sampler:
        time.sleep(seconds)
    return sampler.mean_watts()
