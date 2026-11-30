"""Exact Adam execution with optimizer moments staged in host memory."""
from __future__ import annotations

import math
from collections.abc import Iterable

import torch


class CPUStagedAdam:
    """Adam with exact float32 moments stored on CPU and chunked CUDA updates.

    The update equation and hyperparameters match ``torch.optim.Adam`` with
    ``weight_decay=0`` and ``amsgrad=False``.  Chunk depth is an execution-only
    choice derived from current device capacity unless a test override is used.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        *,
        lr: float,
        betas: tuple[float, float],
        eps: float,
        weight_decay: float = 0.0,
        max_chunk_elements: int | None = None,
    ):
        self.params = tuple(params)
        if not self.params:
            raise ValueError("optimizer requires at least one parameter")
        if weight_decay != 0.0:
            raise ValueError("CPUStagedAdam supports the approved zero weight decay only")
        if lr <= 0 or eps <= 0 or not (0 <= betas[0] < 1 and 0 <= betas[1] < 1):
            raise ValueError("invalid Adam hyperparameters")
        if max_chunk_elements is not None and int(max_chunk_elements) <= 0:
            raise ValueError("max_chunk_elements must be positive")
        self.param_groups = [{
            "params": list(self.params), "lr": float(lr), "betas": tuple(betas),
            "eps": float(eps), "weight_decay": 0.0,
        }]
        self.state = {}
        self.max_chunk_elements = None if max_chunk_elements is None else int(max_chunk_elements)

    @staticmethod
    def _host_zeros(parameter: torch.Tensor) -> torch.Tensor:
        pin = parameter.device.type == "cuda" and torch.cuda.is_available()
        try:
            return torch.zeros(parameter.shape, dtype=parameter.dtype, device="cpu", pin_memory=pin)
        except RuntimeError:
            return torch.zeros(parameter.shape, dtype=parameter.dtype, device="cpu")

    def _chunk_elements(self, parameter: torch.Tensor) -> int:
        if self.max_chunk_elements is not None:
            return min(parameter.numel(), self.max_chunk_elements)
        if parameter.device.type != "cuda" or not torch.cuda.is_available():
            return parameter.numel()
        free_bytes, _total_bytes = torch.cuda.mem_get_info(parameter.device)
        reclaimable = max(
            0,
            int(torch.cuda.memory_reserved(parameter.device))
            - int(torch.cuda.memory_allocated(parameter.device)),
        )
        # Cached reservations can be reclaimed, but cap the staging chunk at
        # half of the runtime parameter tensor. This generic shape-derived cap
        # prevents a later iteration from expanding to a full-grid Adam
        # update merely because the allocator cache grew.
        usable = max(1, (int(free_bytes) + reclaimable) // 2)
        shape_cap = max(1, parameter.numel() // 4)
        bytes_per_element = 3 * parameter.element_size()
        return max(1, min(parameter.numel(), shape_cap, usable // bytes_per_element))

    def zero_grad(self, set_to_none: bool = True) -> None:
        for parameter in self.params:
            if set_to_none:
                parameter.grad = None
            elif parameter.grad is not None:
                parameter.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        group = self.param_groups[0]
        beta1, beta2 = group["betas"]
        for parameter in self.params:
            gradient = parameter.grad
            if gradient is None:
                continue
            if gradient.is_sparse:
                raise RuntimeError("CPUStagedAdam does not support sparse gradients")
            state = self.state.get(parameter)
            if state is None:
                state = {
                    "step": torch.tensor(0.0, dtype=torch.float32, device="cpu"),
                    "exp_avg": self._host_zeros(parameter),
                    "exp_avg_sq": self._host_zeros(parameter),
                }
                self.state[parameter] = state
            state["step"].add_(1.0)
            step = int(state["step"].item())
            bias_correction1 = 1.0 - beta1 ** step
            bias_correction2_sqrt = math.sqrt(1.0 - beta2 ** step)
            step_size = group["lr"] / bias_correction1
            flat_parameter = parameter.reshape(-1)
            flat_gradient = gradient.reshape(-1)
            flat_avg = state["exp_avg"].reshape(-1)
            flat_avg_sq = state["exp_avg_sq"].reshape(-1)
            chunk_elements = self._chunk_elements(parameter)
            for start in range(0, parameter.numel(), chunk_elements):
                end = min(parameter.numel(), start + chunk_elements)
                grad_chunk = flat_gradient[start:end]
                avg_chunk = flat_avg[start:end].to(parameter.device, non_blocking=flat_avg.is_pinned())
                avg_sq_chunk = flat_avg_sq[start:end].to(parameter.device, non_blocking=flat_avg_sq.is_pinned())
                avg_chunk.mul_(beta1).add_(grad_chunk, alpha=1.0 - beta1)
                avg_sq_chunk.mul_(beta2).addcmul_(grad_chunk, grad_chunk, value=1.0 - beta2)
                denominator = avg_sq_chunk.sqrt().div_(bias_correction2_sqrt).add_(group["eps"])
                flat_parameter[start:end].addcdiv_(avg_chunk, denominator, value=-step_size)
                flat_avg[start:end].copy_(avg_chunk, non_blocking=flat_avg.is_pinned())
                flat_avg_sq[start:end].copy_(avg_sq_chunk, non_blocking=flat_avg_sq.is_pinned())
            if parameter.device.type == "cuda":
                torch.cuda.synchronize(parameter.device)

    def state_dict(self) -> dict:
        states = []
        for parameter in self.params:
            state = self.state.get(parameter)
            states.append(None if state is None else {
                "step": state["step"].clone(),
                "exp_avg": state["exp_avg"].clone(),
                "exp_avg_sq": state["exp_avg_sq"].clone(),
            })
        group = {key: value for key, value in self.param_groups[0].items() if key != "params"}
        return {"state": states, "param_groups": [{**group, "params": list(range(len(self.params)))}]}

    def load_state_dict(self, payload: dict) -> None:
        states = payload.get("state", [])
        if len(states) != len(self.params):
            raise ValueError("optimizer state parameter count mismatch")
        for parameter, item in zip(self.params, states):
            if item is None:
                self.state.pop(parameter, None)
                continue
            if tuple(item["exp_avg"].shape) != tuple(parameter.shape):
                raise ValueError("optimizer state shape mismatch")
            self.state[parameter] = {
                "step": item["step"].detach().to("cpu", dtype=torch.float32).clone(),
                "exp_avg": item["exp_avg"].detach().to("cpu", dtype=parameter.dtype).clone(),
                "exp_avg_sq": item["exp_avg_sq"].detach().to("cpu", dtype=parameter.dtype).clone(),
            }
