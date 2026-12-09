import torch


IGNORE_INDEX = -100


def collate_sft(
    examples: list[dict[str, torch.Tensor]], pad_token_id: int
) -> dict[str, torch.Tensor]:
    """Дополнить примеры справа и собрать входы, маску внимания и цели."""
    if not examples:
        raise ValueError('Ожидается хотя бы один пример.')

    max_length = max(example['input_ids'].numel() for example in examples)
    batch_shape = (len(examples), max_length)
    batch_input_ids = torch.full(batch_shape, pad_token_id, dtype=torch.long)
    batch_labels = torch.full(batch_shape, IGNORE_INDEX, dtype=torch.long)
    attention_mask = torch.zeros(batch_shape, dtype=torch.long)

    for row, example in enumerate(examples):
        ids = example['input_ids']
        labels = example['labels']
        length = ids.numel()
        if ids.ndim != 1 or labels.shape != ids.shape or length == 0:
            raise ValueError('Ожидаются непустые input_ids и labels формы [T].')

        batch_input_ids[row, :length] = ids
        batch_labels[row, :length] = labels
        attention_mask[row, :length] = 1

    return {'input_ids': batch_input_ids, 'attention_mask': attention_mask, 'labels': batch_labels}


def sft_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Средняя отрицательная log-вероятность целевых токенов ответа."""
    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError('Ожидаются logits [B, T, V] и labels [B, T].')

    shifted_labels = labels[:, 1:]
    active_targets = shifted_labels != IGNORE_INDEX
    target_ids = shifted_labels[active_targets]
    if target_ids.numel() == 0:
        raise ValueError('После сдвига в батче должна остаться хотя бы одна цель.')

    target_logits = logits[:, :-1, :][active_targets].float()
    log_probs = target_logits.log_softmax(dim=-1)
    target_log_probs = log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1))
    return -target_log_probs.mean()
