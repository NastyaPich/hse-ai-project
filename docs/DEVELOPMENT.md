# Руководство по разработке

## 📁 Структура репозитория

```
├── data/                  # данные (подробнее — раздел «Данные» ниже)
│   ├── raw/               # архив Kaggle; распакованные CSV в raw/london/ (в git не храним)
│   ├── external/          # внешние данные: станции, почтовые индексы, IMD (снимок, в git)
│   └── processed/         # таблицы с признаками (в git не храним)
├── notebooks/
│   ├── EDA.ipynb          # разведочный анализ (чекпойнт 2)
│   ├── ML.ipynb           # решение чекпойнта 3: сравнение трёх шагов и прогноз на 2024 год
│   ├── Model1.ipynb       # исходная линейная модель для сравнения
│   ├── LinearRegression.ipynb  # исходный ноутбук Модели 1
│   └── ML_legacy.ipynb    # предыдущие эксперименты с KNN, Ridge, Lasso и LightGBM
├── src/                   # код проекта
│   ├── build_dataset.py   # сборка основной базы одной командой + список итоговых признаков (KEEP)
│   ├── clean.py           # очистка: флаги дубликатов, ошибок и т.п. (строки не удаляются), заполнение пропусков
│   ├── add_features.py    # добавление признаков (одна функция на группу)
│   ├── fetch_external.py  # скачивание внешних данных: станции (OpenStreetMap), район и LSOA (postcodes.io)
│   ├── ablation.py        # проверка вклада групп признаков (абляция, 2021–2023)
│   ├── ml_utils.py        # модели: временные фолды, признаки, метрики, KNN / линейные / LightGBM
│   └── train_models.py    # все расчёты моделей по шагам (--stage), результаты в reports/ml_*.csv
├── reports/               # результаты экспериментов (небольшие таблицы) и отчёты
│   ├── ablation_multi_result.csv    # результат абляции (src/ablation.py)
│   ├── practical_applicability.pdf  # практическая применимость (чекпойнт 2)
│   ├── ml_folds.csv                 # фолды 2021–2023: сколько строк в обучении и проверке
│   ├── ml_results.csv               # все модели и опыты по годам: ключевая и вспомогательные метрики
│   ├── ml_tuning.csv                # подбор гиперпараметров (KNN, Ridge, Lasso, LightGBM)
│   ├── ml_errors.csv                # ошибки по группам объектов
│   ├── ml_importance.csv            # важность признаков (SHAP) и коэффициенты Ridge
│   ├── ml_area.csv                  # гипотеза «больше площадь — ниже цена за м²»
│   ├── ml_best.json                 # выбранные настройки моделей
│   ├── test_predictions.csv         # прогноз цены для test 2024
│   └── checkpoint3_notes.md         # заметки чекпойнта 3: решения, итоговые числа, что пробовали
├── models/                # обученная модель (lgbm_final.txt в git не храним, описание .json храним)
├── FEATURES.md            # признаки: источники, защита от утечек, очистка, результаты абляции
├── CLAUDE.md              # контекст проекта для Claude Code
├── requirements.txt       # зависимости Python
└── README.md
```

Код сервиса на FastAPI находится в папке `service/`.

## 💾 Данные

В git хранятся только исходные данные: архив соревнования и внешние данные (`data/external/`, 6,4 МБ). Собранная база в git не хранится: она собирается из них одной командой, всегда одинаково. Что где лежит:

```
data/
├── raw/
│   ├── london-house-price-prediction-advanced-techniques.zip   # архив Kaggle (в git)
│   └── london/            # распакованные train.csv, test.csv (необязательно: скрипты и EDA читают архив)
├── external/              # внешние данные для признаков (в git, снимок на момент расчёта признаков)
│   ├── stations_london.csv        # станции: python src/fetch_external.py stations
│   ├── postcode_lookup.csv        # район и LSOA: python src/fetch_external.py postcodes
│   └── ID 2019 for London.xlsx    # IMD 2019, скачать вручную
└── processed/             # результат python src/build_dataset.py
    ├── train_enriched.csv, test_enriched.csv   # все признаки и флаги
    └── train_final.csv, test_final.csv         # итоговый набор
```

| Файл | Источник | Как получить |
|------|----------|--------------|
| `train.csv`, `test.csv` | [Kaggle: London House Price Prediction: Advanced Techniques](https://www.kaggle.com/competitions/london-house-price-prediction-advanced-techniques) | архив в git, распаковывать не обязательно |
| `stations_london.csv` | OpenStreetMap (ODbL) через Overpass API | `python src/fetch_external.py stations` (нужен интернет) |
| `postcode_lookup.csv` | [postcodes.io](https://postcodes.io) (ONS Postcode Directory) | `python src/fetch_external.py postcodes` (нужен интернет) |
| `ID 2019 for London.xlsx` | English Indices of Deprivation 2019 (OGL v3), [London Datastore](https://data.london.gov.uk/dataset/indices-of-deprivation) | скачан вручную |

**Почему внешние данные лежат в git.** Станции OpenStreetMap и справочник почтовых индексов постоянно обновляются: если скачать их заново, признаки получатся немного другими и числа в EDA и абляции не совпадут. Поэтому в git лежит снимок, по которому считались признаки, и база из репозитория всегда собирается одинаково. Скрипт `src/fetch_external.py` показывает, как файлы получены, и позволяет обновить их. Лицензии разрешают распространение с указанием источника: OpenStreetMap — ODbL (© участники OpenStreetMap), IMD 2019 и ONS Postcode Directory — Open Government Licence v3.

Подробно о признаках, источниках и защите от утечек: [`FEATURES.md`](../FEATURES.md).

## Воспроизведение экспериментов

Все команды выполняются из корня репозитория.

**1. Окружение**

```bash
pip install -r requirements.txt
```

**2. Основная база.** Следуйте [инструкции по сборке](../data/BUILD_DATASET.md).

**3. EDA.** Откройте `notebooks/EDA.ipynb` и запустите все ячейки по порядку (Run All). Разделы 1–6 читают исходные данные (распакованные CSV, архив или скачивают архив с GitHub), раздел 7 — базу из шага 2.

**4. Обновление внешних данных.** При необходимости следуйте [инструкции в папке data](../data/BUILD_DATASET.md#обновление-внешних-данных).

**5. Проверка вклада групп признаков** (абляция на 2021–2023 годах, 10–30 минут в зависимости от компьютера):

```bash
python src/ablation.py --train data/processed/train_enriched.csv
```

Результат: `reports/ablation_multi_result.csv`. Для быстрой проверки можно взять один год: `--years 2023`.

**6. Модели (чекпойнт 3).** Соберите базу на шаге 2 и выполните все ячейки
[ML.ipynb](../notebooks/ML.ipynb). Запуск из корня репозитория:

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/ML.ipynb
```

Ноутбук сравнивает [Модель 1](../notebooks/Model1.ipynb) с тремя обновлениями.
Подбор параметров идёт по 2020–2022 годам, отдельная проверка — по 2023 году.
Прогнозы для `test_final.csv` за 2024 год находятся в таблице `predictions` в ноутбуке.
В `test_final.csv` нет фактических цен для расчёта метрик.

Прежние эксперименты с KNN, Lasso и LightGBM описаны в
[ML_legacy.ipynb](../notebooks/ML_legacy.ipynb) и
[заметках к прежним экспериментам](../reports/checkpoint3_notes.md).
Их расчёты запускаются отдельной командой:

```bash
python src/train_models.py
```

или по шагам: `--stage folds | baselines | knn | linear | lgb | analysis | final`. Результаты: таблицы `reports/ml_*.csv`, прогноз для test 2024 `reports/test_predictions.csv`, модель `models/lgbm_final.txt`. Фолды кэшируются в `data/processed/folds/` (если база пересобрана, папку нужно удалить). Ноутбук с объяснениями, графиками и выводами только читает эти таблицы:

```bash
cd notebooks && jupyter nbconvert --to notebook --execute --inplace ML_legacy.ipynb
```

## Чекпойнт 4. ML-сервис

FastAPI возвращает прогноз цены продажи жилья в Лондоне в фунтах. Используется
Ridge с `alpha=1000` из [ML.ipynb](../notebooks/ML.ipynb), обученная на 262 393 сделках
1995–2023 годов после очистки. При сборке образа модель обучается и сохраняется
вместе с её преобразованиями. При запуске API модель загружается один раз.

### Запуск и проверка API

Короткая инструкция запуска находится в [основном README](../README.md#чекпойнт-4-ml-сервис).

Для ручной проверки откройте
[Swagger UI](http://127.0.0.1:8000/docs) или вызовите API:

```bash
curl -f http://127.0.0.1:8000/info
curl -f -X POST http://127.0.0.1:8000/forward \
  -H 'Content-Type: application/json' \
  -d '{
    "floorAreaSqM": 80, "bedrooms": 2, "bathrooms": 1, "livingRooms": 1,
    "sale_year": 2024, "sale_month": 5, "pt_group": "Flat",
    "tenure": "Leasehold", "currentEnergyRating": "C", "outcode": "SE1"
  }'
```

Ответ `201` содержит `id`, `price_gbp`, `model_version`, `created_at` и
`latency_ms`. Поля жилья, год, месяц и почтовый район обязательны.
Дополнительные факторы из EDA можно передать в JSON, если они известны.
Для отсутствующих дополнительных числовых факторов модель использует медианы
обучения и учитывает индикаторы пропусков. Список полей и единицы измерения
соответствуют [описанию признаков](../FEATURES.md). Геокодирование адреса
и поиск прошлых продаж в реальном времени в этот интерфейс не входят.

| Маршрут | Назначение |
|---|---|
| `GET /info`, `GET /health` | Описание модели и проверка готовности |
| `POST /forward` | Прогноз и запись результата в PostgreSQL |
| `POST /token` | JWT на 30 минут по учётным данным из окружения |
| `GET /history`, `GET /history/{id}` | История и отдельная запись, доступны по JWT. Параметры списка: `limit`, `offset`, `min_price` |
| `GET /stats` | По JWT: число записей и p50, p95, p99 времени инференса среди сохранённых прогнозов |
| `DELETE /history` | По JWT: удалить историю и получить число удалённых записей |

Для защищённых маршрутов выберите **Authorize** в Swagger и введите учётные
данные администратора. При запросе из терминала получите токен через
`POST /token` с полями формы `username` и `password`, затем передайте его в
заголовке `Authorization: Bearer <токен>`. История хранит результаты, версию
модели и задержку. Остановить контейнеры можно командой `docker compose down`.

### Проверки

Из корня проекта с Python 3.12 установите зависимости:

```bash
pip install -r requirements-dev.txt
```

Подготовьте базу по [инструкции в папке data](../data/BUILD_DATASET.md), затем выполните:

```bash
python -m service.train
ruff check
mypy
pytest -q
```

Тесты используют отдельно мигрированную временную SQLite и обученный артефакт.
Контейнерный запуск использует PostgreSQL.
