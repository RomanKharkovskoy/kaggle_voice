# ASR 2026 - Распознавание русских чисел

## Основная идея

Выводим **русскую словесную форму**, а не цифры -> парсим обратно в числа:
- Словарь из 21 класса (естественное выравнивание)
- Крошечная триграмная LM над числовыми словами
- LB 7.12 -> 4.25 благодаря pseudo-labeling тестового набора с 3-seed ансамблем

## Результаты

- **Dev CER**: 0.0506 (в домене 0.039, вне домена 0.072)
- **Точность чисел**: 77.97%
- **Обучение**: 12.5k размеченных + 2.6k pseudo-меток
- **Скорость**: 58 мин (GTX 1650) / 12 мин (RTX 4090)

## Архитектура

**Mel(80) -> Conv(4x stride) -> 6-layer Transformer(d=256) -> CTC(21)**

- Mel-спектрограмма (16 kHz моно)
- Pre-norm Transformer энкодер
- CTC голова над 21-классным кириллическим алфавитом
- Инференс: prefix-beam search (w=16) + триграмная LM + vocab-snap + парсер

## Обучение

**Конфиг**: 50 эпох, batch 32, AdamW (3e-4), EMA (0.999), fp16 + gradient checkpointing  
**Аугментации**: шум, speed perturb, MP3 кодек, потеря пакетов, peak attenuate, SpecAugment  
**Sampler**: сбалансирован по спикерам (инверсное взвешивание частоты)

## Pseudo-labels

1. Обучить 3 варианта с разными seed'ами (1337, 1338, 1339) на `train.jsonl`
2. Голосование предсказаний на тестовом наборе (>=2/3 согласия)
3. **2,572 / 2,582 клипа прошли фильтр** -> `train_plus_pseudo.jsonl`
4. Переобучить с нуля (seed 1338) -> **-40% улучшение LB**

## Воспроизведение

**Только инференс** (2 мин):
```bash
uv venv --python 3.12 .venv && uv sync
make data
make predict-test RUN_ID=2026-04-20-small-ctc-v1-v1_2_pseudo_s1338
make submit RUN_ID=2026-04-20-small-ctc-v1-v1_2_pseudo_s1338
```

**Полное обучение** (1.5 ч на RTX 4090):
```bash
make data manifests precache
for s in 1337 1338 1339; do
  make train CFG=small_ctc_v1_teacher_s${s}
  make predict-test RUN_ID=2026-04-20-small-ctc-v1-v1_teacher_s${s}
done
make pseudo-label RUN_IDS="..."
make train CFG=small_ctc_v1_2_pseudo_s1338
make full-pipeline RUN_ID=2026-04-20-small-ctc-v1-v1_2_pseudo_s1338
```

