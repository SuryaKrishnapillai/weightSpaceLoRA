"""Two-point MeZo/SPSA with seed replay and one parameter-sized noise tensor."""
import math
import torch


class MeZO:
    def __init__(self, parameters, lr, epsilon):
        self.parameters = [p for p in parameters if p.requires_grad]
        self.lr, self.epsilon = lr, epsilon
        if not self.parameters or lr <= 0 or epsilon <= 0:
            raise ValueError('Parameters, positive lr and epsilon required')
        if any(p.dtype != torch.float32 for p in self.parameters):
            raise ValueError('Use float32 parameters to preserve small MeZo updates')

    @torch.no_grad()
    def shift(self, seed, scale):
        generators = {}
        for p in self.parameters:
            device = str(p.device)
            if device not in generators:
                generators[device] = torch.Generator(device=p.device).manual_seed(seed)
            noise = torch.randn(p.shape, generator=generators[device], device=p.device, dtype=p.dtype)
            p.add_(noise, alpha=scale)

    @torch.no_grad()
    def step(self, closure, seed):
        # The closure must be deterministic on a fixed minibatch (model.eval()).
        offset = 0
        try:
            self.shift(seed, self.epsilon)
            offset = 1
            plus = float(closure())
            self.shift(seed, -2 * self.epsilon)
            offset = -1
            minus = float(closure())
        finally:
            if offset:
                self.shift(seed, -offset * self.epsilon)
        derivative = (plus - minus) / (2 * self.epsilon)
        if not math.isfinite(derivative):
            raise FloatingPointError('Nonfinite directional derivative; parameters restored')
        self.shift(seed, -self.lr * derivative)
        return {'loss_plus': plus, 'loss_minus': minus, 'directional_derivative': derivative}
