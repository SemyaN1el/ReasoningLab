import json
import sqlite3
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

import torch


class GRPOCheckpoint:
    """Хранить завершённые группы и согласованное состояние обучения в SQLite."""

    def __init__(self, path: Path, config: dict, *, resume: bool) -> None:
        if resume and not path.is_file():
            raise FileNotFoundError(f'Чекпойнт для возобновления не найден: {path}')
        if not resume and path.exists():
            raise FileExistsError(f'Чекпойнт уже существует: {path}')

        config_json = json.dumps(config, ensure_ascii=False, sort_keys=True, allow_nan=False)
        self._config = config_json
        self._database = sqlite3.connect(path, timeout=1)
        try:
            self._database.execute('PRAGMA locking_mode = EXCLUSIVE')
            self._database.execute('PRAGMA synchronous = FULL')
            with self._database:
                self._database.execute('BEGIN EXCLUSIVE')
                if resume:
                    version, = self._database.execute('PRAGMA user_version').fetchone()
                    if version != 1:
                        raise ValueError(f'Неподдерживаемая версия чекпойнта: {version}.')
                    saved_config, position = self._database.execute(
                        'SELECT config, position FROM run_state WHERE id = 1',
                    ).fetchone()
                    if saved_config != config_json:
                        raise ValueError('Конфигурация запуска отличается от конфигурации чекпойнта.')
                    self.position = position
                else:
                    self._database.execute('PRAGMA user_version = 1')
                    self._database.execute(
                        'CREATE TABLE run_state (id INTEGER PRIMARY KEY, config TEXT, position INTEGER, state BLOB)',
                    )
                    self._database.execute('CREATE TABLE rounds (position INTEGER PRIMARY KEY, entry TEXT NOT NULL)')
                    self._database.execute('CREATE TABLE adapters (position INTEGER PRIMARY KEY, weights BLOB NOT NULL)')
                    self._database.execute('INSERT INTO run_state VALUES (1, ?, 0, NULL)', (config_json,))
                    self.position = 0
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self._database.close()

    def save(
        self,
        rounds: list[dict],
        adapter: bytes,
        optimizer: torch.optim.Optimizer,
        progress: dict,
    ) -> None:
        """Зафиксировать журнал, веса и AdamW в одной транзакции."""
        position = self.position + len(rounds)
        state = BytesIO()
        torch.save({'optimizer': optimizer.state_dict(), 'progress': progress}, state)
        with self._database:
            self._database.executemany(
                'INSERT INTO rounds VALUES (?, ?)',
                (
                    (number, json.dumps(row, ensure_ascii=False, allow_nan=False))
                    for number, row in enumerate(rounds, start=self.position + 1)
                ),
            )
            self._database.execute('INSERT INTO adapters VALUES (?, ?)', (position, adapter))
            self._database.execute(
                'UPDATE run_state SET position = ?, state = ? WHERE id = 1',
                (position, state.getvalue()),
            )
        self.position = position

    def adapter(self, position: int | None = None) -> bytes:
        """Получить веса LoRA после указанного числа обработанных групп."""
        position = self.position if position is None else position
        row = self._database.execute('SELECT weights FROM adapters WHERE position = ?', (position,)).fetchone()
        if row is None:
            raise ValueError(f'Адаптер после группы {position} не сохранён.')
        return row[0]

    def restore(self, optimizer: torch.optim.Optimizer) -> tuple[bytes, dict]:
        state_bytes, = self._database.execute('SELECT state FROM run_state WHERE id = 1').fetchone()
        if state_bytes is None:
            raise ValueError('Состояние обучения ещё не сохранено.')
        adapter = self.adapter()
        state = torch.load(BytesIO(state_bytes), map_location='cpu', weights_only=True)
        optimizer.load_state_dict(state['optimizer'])
        return adapter, state['progress']

    def rounds(self) -> Iterator[dict]:
        """Читать записи в порядке обработки групп."""
        for entry, in self._database.execute('SELECT entry FROM rounds ORDER BY position'):
            yield json.loads(entry)

    def write_report(self, path: Path, summary: dict, *, status: Literal['paused', 'completed'] = 'completed') -> None:
        """Записать прежний формат run.json, читая журнал построчно."""
        result = json.dumps({'status': status, 'summary': summary}, allow_nan=False)
        output = NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False)
        temporary_path = Path(output.name)
        try:
            with output:
                output.write(f'{result[:-1]}, "config": {self._config}, "rounds": [\n')
                for position, (entry,) in enumerate(self._database.execute('SELECT entry FROM rounds ORDER BY position')):
                    if position:
                        output.write(',\n')
                    output.write(entry)
                output.write('\n]}\n')
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
