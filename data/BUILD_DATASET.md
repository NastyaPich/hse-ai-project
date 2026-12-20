# Сборка базы данных

Команды выполняются из корня репозитория. Для обычной сборки используются исходные данные и снимок внешних данных из репозитория.

## Установка зависимостей

```bash
pip install -r requirements.txt
```

## Сборка основной базы

```bash
python src/build_dataset.py
```

Скрипт берёт всё из репозитория: исходные данные прямо из архива Kaggle (распаковывать не нужно) и внешние данные из `data/external/`. Интернет не нужен. Результат в `data/processed/`: `train_enriched.csv` и `test_enriched.csv` (все признаки и флаги очистки), `train_final.csv` и `test_final.csv` (итоговые 15 признаков, флаги и заполненные пропуски). Почему выбраны именно эти признаки, описано в [`FEATURES.md`](../FEATURES.md) и в разделе 7 [EDA.ipynb](../notebooks/EDA.ipynb).

## Проверка контрольных сумм

```bash
sha256sum data/processed/train_final.csv data/processed/test_final.csv
```

Ожидаемый результат (pandas 3.0.5, numpy 2.5.3):

```
657288d7cf47ab92077f464c8fc040c47e317650c7ad3088a1d108f8d91bcff6  data/processed/train_final.csv
1d83d76ed7d113630eae0924450dd7159ebeb1da5eb10398e0490e31503dc667  data/processed/test_final.csv
```

Сборка с нуля из репозитория проверена: все четыре файла совпадают с базой, по которой считались EDA и модели. С другими версиями pandas и numpy суммы могут отличаться из-за записи дробных чисел (последние знаки после запятой), сами значения при этом те же.

## Обновление внешних данных

Этот шаг необязателен и требует интернета. Числа в EDA и абляции после обновления могут измениться.

```bash
python src/fetch_external.py stations
```

```bash
python src/fetch_external.py postcodes
```

Файл IMD 2019 (`ID 2019 for London.xlsx`) скачивается вручную с [London Datastore](https://data.london.gov.uk/dataset/indices-of-deprivation) в `data/external/`.
