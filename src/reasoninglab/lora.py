import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    """Линейный слой с замороженными весами и обучаемой поправкой LoRA."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        if not 1 <= rank <= min(base.in_features, base.out_features):
            raise ValueError('Ранг должен быть положительным и помещаться в обе размерности слоя.')
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError('alpha должна быть положительным конечным числом.')

        device = base.weight.device
        self.scale = alpha / rank
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=device, dtype=torch.float32))
        nn.init.normal_(self.A, std=1 / math.sqrt(base.in_features))
        self.base = base.requires_grad_(False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base_output = self.base(inputs)
        projected = F.linear(inputs.to(self.A.dtype), self.A)
        update = F.linear(projected, self.B) * self.scale
        return (base_output + update).to(base_output.dtype)


def add_qwen_lora(model: nn.Module, rank: int, alpha: float) -> list[LoRALinear]:
    """Подключить LoRA к q_proj и v_proj каждого слоя Qwen."""
    targets = [
        (layer.self_attn, name)
        for layer in model.model.layers
        for name in ('q_proj', 'v_proj')
    ]
    projections = [getattr(attention, name) for attention, name in targets]
    if not projections or any(not isinstance(projection, nn.Linear) for projection in projections):
        raise ValueError('Ожидаются исходные линейные q_proj и v_proj во всех слоях Qwen.')

    adapters = [LoRALinear(projection, rank, alpha) for projection in projections]
    model.requires_grad_(False)
    for (attention, name), adapter in zip(targets, adapters, strict=True):
        setattr(attention, name, adapter)
    return adapters


def lora_parameters(model: nn.Module) -> dict[str, nn.Parameter]:
    """Вернуть имена и параметры подключённых адаптеров."""
    return {
        f'{name}.{matrix}' if name else matrix: getattr(module, matrix)
        for name, module in model.named_modules()
        if isinstance(module, LoRALinear)
        for matrix in ('A', 'B')
    }


@torch.no_grad()
def load_lora_weights(model: nn.Module, weights: dict[str, torch.Tensor]) -> None:
    """Проверить и загрузить параметры адаптера в модель с LoRA."""
    parameters = lora_parameters(model)
    if not parameters or parameters.keys() != weights.keys():
        raise ValueError('Ключи весов адаптера не совпадают с подключёнными слоями LoRA.')

    for name, parameter in parameters.items():
        weight = weights[name]
        if weight.shape != parameter.shape or weight.dtype != parameter.dtype:
            raise ValueError(f'Некорректная форма или dtype веса {name}.')

    for name, parameter in parameters.items():
        parameter.copy_(weights[name])
