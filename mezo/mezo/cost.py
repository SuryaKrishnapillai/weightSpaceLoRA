"""Modal list-price estimates for one capped Function worker."""

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Worker:
    # Same machine and list prices as lora_finetune's H100 training worker, so costs compare directly.
    gpu: str = "H100!"
    cpu_cores: int = 4
    memory_mib: int = 16384
    startup_seconds: int = 300
    scaledown_seconds: int = 2
    finalization_seconds: int = 30
    max_timeout_seconds: int = 7200  # hard cap: no job runs longer than two hours
    # https://modal.com/pricing (standard Function list rates, checked 2026-11-22)
    gpu_usd_per_second: float = 0.001097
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


WORKER = Worker()  # H100: every reported run uses this
