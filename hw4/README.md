# ДЗ 4 — классификация эмоций

Дообучил Qwen2.5-0.5B-Instruct на `dair-ai/emotion` через LoRA (PEFT и TRL). В каждом примере ответ состоит из одной метки и токена конца ответа. Токены запроса исключены из loss.

Для обучения взял 6000 примеров из train, для валидации — 512 из validation. На полном тесте 2000 примеров сравнил исходную модель и модель с адаптером, загруженным с диска. Обе генерируют ответ greedy decoding. Ответы вне списка меток считаются ошибками.

| модель | accuracy | macro-F1 |
|---|---:|---:|
| исходная Qwen | 24,40% | 0,193 |
| Qwen с LoRA | 91,15% | 0,866 |

После одной эпохи loss на validation снизился с 1,033 до 0,091. Метрики по классам лежат в `results/`, обученный адаптер — в `adapter/`.

Запуск из корня репозитория на Python 3.12 с NVIDIA GPU.

```powershell
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r hw4/requirements.txt
python -m hw4.run train --output hw4/runs
python -m hw4.run evaluate --output hw4/runs
python -m hw4.run evaluate --output hw4/runs --adapter hw4/runs/adapter
```

Настройки запуска лежат в `hw4/config.json`. Чтобы проверить готовый адаптер, передайте `--adapter hw4/adapter` в последней команде.
