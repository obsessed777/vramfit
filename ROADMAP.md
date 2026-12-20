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

## Выполнено в v0.2 (релизная версия)
- [x] **Авто-определение локальной GPU** (`nvidia-smi` на Windows/Linux, `sysctl` на macOS), чтобы `vramfit pick` и `vramfit ui` работали вообще без флага `-g`.
- [x] **Расширенный каталог моделей (33 модели):** добавлены **Qwen 3** (1.7B, 4B, 8B, 14B, 32B, 30B-A3B MoE), **Gemma 3** (4B, 12B, 27B), **Llama 3.2 1B**, **Mistral Nemo 12B**, **Codestral 22B**, **Phi-4 Mini** + команда `vramfit models`.
- [x] **Расширенная база видеокарт (39 GPU):** NVIDIA GTX 1660 / RTX 20–50 серий, AMD RX 7800XT/7900XT/7900XTX, Apple Silicon M1–M4 Pro/Max/Ultra (16–192 ГБ), Datacenter (T4, L4, A10G, A40, L40S, A100, H100, H200, B200).
- [x] **Интерактивный TUI (`vramfit ui`)** на Textual — живой поиск, переключение GPU/Mode/Quant/Ctx, инспектор памяти справа, копирование команды по `Enter`.
- [x] **Улучшенный парсер Hugging Face:** поддержка полных URL с `huggingface.co`, авто-определение пре-квантизированных чекпоинтов (`AWQ`/`GPTQ`/`bitsandbytes`/`FP8`), короткие имена (`vramfit qwen3:8b`).
- [x] **22 теста** (включая сценарии «новичков» и headless-тест TUI).
- [x] **Выложено на GitHub:** `https://github.com/obsessed777/vramfit`

---

## Бэклог (если захочется развивать дальше, v0.3+)
- [ ] Публикация в PyPI (`pip install vramfit`) и пост на `r/LocalLLaMA`.
- [ ] **Multi-GPU** (`--num-gpus 2/4/8`, Tensor Parallel / Data Parallel).
- [ ] **CPU/RAM Offloading** — оценка скорости при частичной выгрузке слоёв в ОЗУ.
- [ ] **Веб-демка на Hugging Face Spaces** поверх библиотеки `vramfit`.

---

## Второй проект в очереди (после релиза `vramfit`)
- [ ] **`llm-from-scratch-100`** — отдельный репозиторий в `Zvezdi_git/` с чистыми реализациями фич LLM (RoPE, GQA, MoE, RMSNorm, KV-cache и др.) в ~100 строк на PyTorch.
