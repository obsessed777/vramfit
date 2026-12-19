# Roadmap и TODO — `vramfit`

**Цель:** лёгкая open-source CLI-утилита + Python-библиотека для расчёта VRAM, скорости и подбора LLM под GPU (ориентир — звёзды на GitHub и портфолио в AI Systems / Research Engineering, темп ~2×2 часа в неделю).

---

## Уже сделано (v0.1 — MVP)
- [x] Каркас Python-пакета (`pyproject.toml`, CLI-команда `vramfit`, Python API `estimate()` / `recommend()`).
- [x] Загрузка `config.json` с Hugging Face (~2 КБ, без скачивания весов) + локальный кэш и поддержка `HF_TOKEN`.
- [x] Точный расчёт параметров (GQA/MQA, SwiGLU, tied embeddings, MoE active vs total).
- [x] Расчёт VRAM для `inference`, `qlora`, `lora`, `full` (веса, KV-cache, градиенты, оптимизаторы, активации с/без gradient checkpointing).
- [x] База 21 GPU (RTX 3060–5090, включая 4060 Ti 8/16 GB, Mac M2–M4, T4, L4, A10G, A100, H100) + кастомный ввод (`24gb`).
- [x] Оценка скорости (`tok/s`) и времени обучения (`--tokens 10M`).
- [x] Автоподбор максимальных `batch_size` и `ctx` под карту (`solver.py`).
- [x] Умный подбор моделей `vramfit pick` (по семейству `--family`, задаче `--task` или «золотая середина»).
- [x] Удобный ввод GPU с пробелами без кавычек + интерактивный выбор при неоднозначности (`4060ti` → 8/16 GB).
- [x] Компактный вывод таблиц под узкие терминалы (`render.py`) + `--json`.
- [x] 11 офлайн-тестов (`tests/test_vramfit.py`).

---

## Следующий шаг (v0.2 — до релиза на GitHub / PyPI)
- [x] **Авто-определение локальной GPU** (`nvidia-smi` на Windows/Linux, `sysctl` на macOS), чтобы `vramfit pick` работал вообще без флага `-g`.
- [x] **Обновить каталог моделей (`catalog.py`):** добавить свежие **Qwen 3** (4B, 8B, 14B, 32B, 30B-A3B MoE) и **Gemma 3** (4B, 12B, 27B).
- [ ] **Упаковка под релиз:**
  - `git init` и пуш на GitHub;
  - записать короткую GIF-демку в шапку `README.md`;
  - опубликовать пакет в PyPI (`pip install vramfit`);
  - написать короткий пост с демкой на `r/LocalLLaMA`.

---

## Бэклог (отложено на v0.3+)
- [ ] **Интерактивный TUI** (`vramfit ui` на базе `textual`) — отложено, пока фокус на полезности и точности расчётов.
- [ ] **Multi-GPU** (`--num-gpus 2/4/8`, Tensor Parallel / Data Parallel).
- [ ] **CPU/RAM Offloading** — оценка скорости, когда модель чуть не влезает в VRAM (актуально для 8–12 ГБ карт).
- [ ] **Веб-демка на Hugging Face Spaces** поверх нашей же библиотеки `vramfit` (чтобы люди могли потыкать без установки).

---

## Второй проект в очереди (после релиза `vramfit`)
- [ ] **`llm-from-scratch-100`** — отдельный репозиторий в `Zvezdi_git/` с чистыми реализациями фич LLM (RoPE, GQA, MoE, RMSNorm, KV-cache и др.) в ~100 строк на PyTorch.
