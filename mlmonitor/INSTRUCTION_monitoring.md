# Мониторинг модели MLAIRQuality: пошаговая инструкция (версия для сдачи)

Что в папке `mlmonitor/`: имитатор потока с тремя кнопками, отчёт о дрейфе (Evidently + собственные PSI/KS), fairness по группам,
экспортёр метрик для Prometheus и конфигурация Prometheus с Alertmanager. Основной код проекта (`src/airquality/`) не изменяется.

## Установка пакета (важно: заменить папку целиком)

1. Удалите старую папку `mlmonitor` в корне проекта и скопируйте новую из архива (так не останется старых версий файлов).
2. Если нужно сохранить результаты прошлых запусков, предварительно скопируйте `mlmonitor\data` и `mlmonitor\output` в другое место.

## Как задание ложится на проект

| Пункт задания | Что делаем |
|---|---|
| Сдвиг age +5 лет | Дрейф A: температура +5 °C |
| Смена распределения целевых классов | Дрейф A: другие доли классов iaq_class |
| Дополнительный дрейф | Дрейф B: старение датчиков MQ-135 и MQ-7 (+1,5σ и +1σ) |
| Evidently ищет дрейф | drift_report, отчёты Evidently |
| Fairness по sex | Fairness по комнате (room_id), дню недели, сезону (в данных нет пола) |
| F1 в Prometheus и алерт | f1_exporter, alerts.yml |

## Шаг 0. Подготовка (один раз)

```powershell
cd "C:\ML Projects\MLProd\product-standard-ml-airquality"
git checkout -b feature/monitoring
poetry add "pandas==3.0.6"
poetry add --group monitoring evidently prometheus-client matplotlib
poetry install --with monitoring
poetry run python -c "import evidently, prometheus_client, matplotlib, pandas; print(pandas.__version__)"
docker compose up -d --build --wait
```
Закрепление pandas==3.0.6 обязательно: Evidently не импортируется с pandas 3.1. Проверьте http://localhost:5001/status и наличие модели в artifacts/.
**Скриншот 1:** вывод проверки импорта (должна напечататься 3.0.6) и страница /status.

## Шаг 1. Имитация потока и дрейфа

```powershell
poetry run python -m mlmonitor.simulator --data data/air_quality_training_dataset_2.csv
```
Откройте http://localhost:8050 и по очереди нажмите «Запустить нормальный режим», «Запустить дрейф A», «Запустить дрейф B». Значения по умолчанию:
шаг 30 минут, 5 комнат, нормальный режим 30 суток (7 200 пакетов), каждый дрейф 15 суток (3 600 пакетов), 64 потока. Пакеты уходят на POST /data.
Если сервер слишком медленный, добавьте `--local` (прогноз считает локальная модель, без БД; готово за секунды).
**Скриншот 2:** страница имитатора с описаниями режимов и таблицей «Итоги запусков».
Для отчёта: сколько пакетов в каждой фазе; как строилась имитация (случайные строки обучающего набора с разбросом 5 % от σ, истинный класс известен);
точность модели по фазам [normal: …, drift_a: …, drift_b: …]. Ожидаемо: при дрейфе A точность меняется слабо, при дрейфе B падает заметно.

## Шаг 2. Поиск дрейфа в Evidently

```powershell
poetry run python -m mlmonitor.drift_report --ref-phase normal --cur-phase drift_a --out mlmonitor/output/drift_a
Invoke-RestMethod -Uri http://localhost:5001/monitoring/drift -Method Post -ContentType 'application/json' -Body '{"current_csv":"sim_current.csv","baseline_csv":"sim_reference.csv"}'

poetry run python -m mlmonitor.drift_report --ref-phase normal --cur-phase drift_b --out mlmonitor/output/drift_b
Invoke-RestMethod -Uri http://localhost:5001/monitoring/drift -Method Post -ContentType 'application/json' -Body '{"current_csv":"sim_current.csv","baseline_csv":"sim_reference.csv"}'
```
Вызов /monitoring/drift делайте сразу после каждого запуска: файлы data/sim_reference.csv и data/sim_current.csv перезаписываются.
HTML-отчёты: `Start-Process mlmonitor\output\drift_a\evidently_drift.html` (и drift_b).
**Скриншоты:** 3 — таблица PSI/KS для дрейфа A; 4 — Evidently drift_a (общий итог и блок temp); 5 — таблица для дрейфа B; 6 — Evidently drift_b (блоки mq135, mq7); 7 — ответ /monitoring/drift для A и B.
Для отчёта: таблица «признаки с дрейфом» по трём источникам (Evidently, скрипт: PSI > 0,2 и p < 0,05, /monitoring/drift);
дрейф A: temp сдвинут на [… σ], PSI = […], распределение true_class изменилось (PSI […]);
дрейф B: дрейф у mq135 (PSI […]) и mq7 (PSI […]), у pred_class PSI […], true_class не меняется: модель видит дрейф входов при прежнем реальном качестве воздуха.

## Шаг 3. Fairness

```powershell
poetry run python -m mlmonitor.fairness_report --phase normal
poetry run python -m mlmonitor.fairness_report --phase drift_a
poetry run python -m mlmonitor.fairness_report --phase drift_b
```
Результаты в mlmonitor\output\ (fairness_<фаза>.md, .png и CSV по группам).
**Скриншоты:** 8 — fairness_normal.png; 9 — fairness_drift_a.png; 10 — fairness_drift_b.png; 11 — таблица по комнатам и строки разрывов (difference, ratio_min_max).
Для отчёта: пояснение, что в данных нет пола и защищаемой группой выбрана комната (плюс день недели и сезон); таблица macro-F1 по комнатам для трёх фаз;
вывод: в норме разрыв между комнатами […] п.п., min/max = […] (порог правила четырёх пятых 0,8); после дрейфа B самая слабая комната [room_N], macro-F1 упал с […] до […];
рекомендация: контролировать F1 по комнатам, а не только в среднем.

## Шаг 4. Экспорт F1 в Prometheus и алерт

Терминал 1:
```powershell
poetry run python -m mlmonitor.f1_exporter --replay --loop
```
Терминал 2:
```powershell
docker compose -f mlmonitor/docker-compose.monitoring.yml up -d
```
Лог проигрывается по порядку normal, drift_a, drift_b (весь цикл около 7 минут). Откройте:
http://localhost:8000/metrics, http://localhost:9090/targets (airquality-model = UP), http://localhost:9090/graph
(airquality_f1_macro, airquality_feature_psi_max), http://localhost:9090/alerts, http://localhost:9093.
Ожидаемо: сначала алертов нет, примерно с 3-й минуты FeatureDriftHigh (дрейф A), примерно с 5-й минуты ModelF1Low (дрейф B); статусы Pending, затем Firing; в конце цикла алерты закрываются.
Если вы меняли alerts.yml: `docker compose -f mlmonitor/docker-compose.monitoring.yml restart prometheus`.
**Скриншоты:** 12 — /metrics; 13 — Targets (UP); 14 — график airquality_f1_macro с падением; 15 — график airquality_feature_psi_max; 16 — Alerts со статусом Firing; 17 — Alertmanager с активным алертом.
Для отчёта: какие метрики экспортируются (окно 500 пакетов, эталон PSI: первые 2 000 пакетов); правила: ModelF1Low (F1 < 0,85 в течение 30 с; порог на 6 п.п. ниже F1 на тесте 0,906),
DangerRecallLow (полнота классов 3-5 ниже 0,9), FeatureDriftHigh (PSI > 0,25); при дрейфе A сработал [FeatureDriftHigh], F1 остался […]; при дрейфе B F1 упал до […] и сработал [ModelF1Low].

## Шаг 5. Фиксация работы

Добавьте в .gitignore строку `mlmonitor/data/`, а в pyproject.toml исключения из файла pyproject_additions.toml (иначе pre-commit не пропустит коммит). Затем:
```powershell
git add mlmonitor pyproject.toml poetry.lock .gitignore
git commit -m "Добавлен мониторинг: имитация дрейфа, Evidently, fairness, Prometheus"
git push -u origin feature/monitoring
```
**Скриншот 18:** история коммитов или pull request на GitHub.

## Итоговый вывод для отчёта

Система мониторинга обнаруживает оба вида дрейфа: сдвиг входного признака и распределения классов (дрейф A) и деградацию датчиков (дрейф B).
Дрейф входов фиксируется через PSI и Evidently ещё до падения F1; падение качества фиксируется через F1 в Prometheus и вызывает алерт.
Fairness по комнатам показывает, что при дрейфе качество падает неравномерно [результат]. Рекомендация: переобучать модель (POST /retrain) при срабатывании ModelF1Low.

## Типичные ошибки

| Сообщение | Причина и решение |
|---|---|
| `Нет данных для фаз normal/drift.` | Лишняя точка в конце команды или неверное имя фазы; допустимы drift_a и drift_b |
| `Could not find a matching version of package prometheus-client.` | Лишняя точка в конце команды poetry add |
| `ImportError: infer_dtype_from_object` при импорте evidently | Нужен pandas==3.0.6 (шаг 0) |
| `No module named 'matplotlib'` | `poetry add --group monitoring matplotlib` |
| `unrecognized arguments: --replay --loop` | Используется старый f1_exporter.py: замените папку mlmonitor целиком файлами из архива |
| Цель airquality-model в состоянии DOWN | Экспортёр не запущен (терминал 1) или порт 8000 занят |
