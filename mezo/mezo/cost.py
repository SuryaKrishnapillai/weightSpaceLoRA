"""Modal list-price estimates for one capped Function worker."""

import math
from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class Worker:
    gpu: str = "L4"
    cpu_cores: int = 2
    memory_mib: int = 16384
    startup_seconds: int = 300
    scaledown_seconds: int = 2
    finalization_seconds: int = 30
    max_timeout_seconds: int = 86400
    # https://modal.com/pricing (standard Function list rates, checked 2026-11-22)
    gpu_usd_per_second: float = 0.000222
    cpu_core_usd_per_second: float = 0.0000131
    memory_gib_usd_per_second: float = 0.00000222

    @property
    def usd_per_second(self) -> float:
        return (self.gpu_usd_per_second + self.cpu_cores * self.cpu_core_usd_per_second
                + self.memory_mib / 1024 * self.memory_gib_usd_per_second)

    def plan(self, budget_usd: float) -> dict:
        overhead = self.startup_seconds + self.scaledown_seconds
        timeout = min(math.floor(budget_usd / self.usd_per_second) - overhead,
                      self.max_timeout_seconds)
        if timeout <= self.finalization_seconds:
            raise ValueError("budget_usd is too small for the configured worker and startup allowance")
        return {
            "worker": asdict(self),
            "budget_usd": budget_usd,
            "usd_per_second": self.usd_per_second,
            "timeout_seconds": timeout,
            "execution_seconds": timeout - self.finalization_seconds,
            "scheduled_compute_usd": (timeout + overhead) * self.usd_per_second,
        }


WORKER = Worker()
A100_WORKER = replace(WORKER, gpu="A100-40GB", gpu_usd_per_second=0.000583)
B200_WORKER = replace(WORKER, gpu="B200", gpu_usd_per_second=0.001736)
