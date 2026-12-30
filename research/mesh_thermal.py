"""Temperature sources. Report ACPI zones separately from CPU package readings."""

import atexit
import ctypes as c
import os
import subprocess
import threading
import time
from pathlib import Path


def temperatures(label, cpu, zone=-1):
    readings = {label: round(cpu, 1) if 0 < cpu < 115 else -1}
    if 0 < zone < 115:
        readings[label + " ACPI"] = round(zone, 1)
    return readings


class Value(c.Structure):
    _fields_ = [("status", c.c_uint32), ("number", c.c_double)]


class Row(c.Structure):
    _fields_ = [("name", c.c_void_p), ("value", Value)]


class Zones:
    """Non-privileged PDH query. This never controls the CPU thermal guard."""

    def __init__(self):
        self.lib = c.WinDLL("pdh")
        self.handle, self.counter = c.c_void_p(), c.c_void_p()
        self.lib.PdhAddEnglishCounterW.argtypes = [
            c.c_void_p,
            c.c_wchar_p,
            c.c_size_t,
            c.POINTER(c.c_void_p),
        ]
        if self.lib.PdhOpenQueryW(None, 0, c.byref(self.handle)):
            raise OSError("PDH")
        if self.lib.PdhAddEnglishCounterW(
            self.handle,
            r"\Thermal Zone Information(*)\High Precision Temperature",
            0,
            c.byref(self.counter),
        ):
            self.close()
            raise OSError("ACPI")

    def sample(self):
        if self.lib.PdhCollectQueryData(self.handle):
            return -1
        count, size = c.c_uint32(), c.c_uint32()
        args = (self.counter, 512, c.byref(size), c.byref(count))
        read = self.lib.PdhGetFormattedCounterArrayW
        read(*args, None)
        if not 0 < size.value <= 65536:
            return -1
        buf = c.create_string_buffer(size.value)
        if read(*args, buf) or count.value * c.sizeof(Row) > c.sizeof(buf):
            return -1
        values = (
            r.value.number / 10 - 273.15
            for r in (Row * count.value).from_buffer(buf)
            if r.value.status in (0, 1)
        )
        return max((v for v in values if 0 < v < 115), default=-1)

    def close(self):
        if self.handle.value:
            self.lib.PdhCloseQuery(self.handle)
            self.handle = c.c_void_p()


class WindowsHeat:
    def __init__(self):
        self.total = self.peak = self.when = self.zone_when = 0.0
        self.current = self.zone_value = -1.0
        self.dead = threading.Event()
        self.process = None
        atexit.register(self.close)
        for target in (self._zones, self._poll):
            threading.Thread(target=target, daemon=True).start()

    def close(self):
        self.dead.set()
        proc = self.process
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                pass

    def _zones(self):
        try:
            z = Zones()
        except (OSError, AttributeError):
            return
        try:
            while not self.dead.is_set():
                self.zone_value, self.zone_when = z.sample(), time.monotonic()
                self.dead.wait(3)
        finally:
            z.close()

    def _poll(self):
        # No raw MSR access, new driver or elevation. Read existing WMI providers.
        source = r"""
$ErrorActionPreference='SilentlyContinue'
$origin=Get-Process -Id __PARENT__
$started=$origin.StartTime
while((Get-Process -Id __PARENT__).StartTime -eq $started){
    $v=$null
    foreach($ns in 'root\LibreHardwareMonitor','root\OpenHardwareMonitor'){
        $v=Get-CimInstance -Namespace $ns -ClassName Sensor -Filter "SensorType='Temperature'" |
            Where-Object { $_.Identifier -match '/(intelcpu|amdcpu|cpu)/' -and $_.Value -gt 0 -and $_.Value -lt 115 }
        if($v){break}
    }
    if(!$v){break}
    [Console]::WriteLine([int](($v | Measure-Object Value -Maximum).Maximum * 100))
    Start-Sleep -Seconds 2
}""".replace("__PARENT__", str(os.getpid()))
        try:
            with subprocess.Popen(
                [
                    str(
                        Path(os.environ["SystemRoot"])
                        / "System32/WindowsPowerShell/v1.0/powershell.exe"
                    ),
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    source,
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
            ) as proc:
                self.process = proc
                if self.dead.is_set():
                    proc.terminate()
                for row in proc.stdout:
                    val = int(row.strip()) / 100
                    if 0 < val < 115:
                        self.current, self.when = val, time.monotonic()
                        self.peak = max(self.peak, val)
        except (OSError, ValueError):
            pass

    def zone(self):
        return self.zone_value if time.monotonic() - self.zone_when < 10 else -1.0

    def temp(self):
        return self.current if time.monotonic() - self.when < 8 else -1.0

    def check(self):
        if self.temp() < 71:
            return
        begin = time.monotonic()
        while self.temp() > 56:
            if time.monotonic() - begin > 120:
                raise TimeoutError("Pausa térmica acima de dois minutos.")
            time.sleep(0.2)
        self.total += time.monotonic() - begin
        if self.temp() < 0:
            raise RuntimeError("O sensor deixou de responder durante a pausa térmica.")
