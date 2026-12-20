# Мониторинг модели MLAIRQuality: пошаговая инструкция (версия для сдачи)

Что в папке `mlmonitor/`: имитатор потока с тремя кнопками, отчёт о дрейфе (Evidently + собственные PSI/KS), fairness по группам,
экспортёр метрик для Prometheus и конфигурация Prometheus с Alertmanager. Основной код проекта (`src/airquality/`) не изменяется.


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
Закрепление pandas==3.0.6 обязательно: Evidently не импортируется с pandas 3.1.


## Шаг 1. Имитация потока и дрейфа

```powershell
poetry run python -m mlmonitor.simulator --data data/air_quality_training_dataset_2.csv
```
Откройте http://localhost:8050 и по очереди нажмите «Запустить нормальный режим», «Запустить дрейф A», «Запустить дрейф B». Значения по умолчанию:
шаг 30 минут, 5 комнат, нормальный режим 30 суток (7 200 пакетов), каждый дрейф 15 суток (3 600 пакетов), 64 потока. Пакеты уходят на POST /data.


## Шаг 2. Поиск дрейфа в Evidently

```powershell
poetry run python -m mlmonitor.drift_report --ref-phase normal --cur-phase drift_a --out mlmonitor/output/drift_a
Invoke-RestMethod -Uri http://localhost:5001/monitoring/drift -Method Post -ContentType 'application/json' -Body '{"current_csv":"sim_current.csv","baseline_csv":"sim_reference.csv"}'

poetry run python -m mlmonitor.drift_report --ref-phase normal --cur-phase drift_b --out mlmonitor/output/drift_b
Invoke-RestMethod -Uri http://localhost:5001/monitoring/drift -Method Post -ContentType 'application/json' -Body '{"current_csv":"sim_current.csv","baseline_csv":"sim_reference.csv"}'
```

HTML-отчёты: `Start-Process mlmonitor\output\drift_a\evidently_drift.html` (и drift_b).


## Шаг 3. Fairness

```powershell
poetry run python -m mlmonitor.fairness_report --phase normal
poetry run python -m mlmonitor.fairness_report --phase drift_a
poetry run python -m mlmonitor.fairness_report --phase drift_b
```
Результаты в mlmonitor\output\ (fairness_<фаза>.md, .png и CSV по группам).


## Шаг 4. Экспорт F1 в Prometheus и алерт

Терминал 1:
```powershell
poetry run python -m mlmonitor.f1_exporter --replay --loop
```
Терминал 2:
```powershell
docker compose -f mlmonitor/docker-compose.monitoring.yml up -d
```
Лог проигрывается по порядку normal, drift_a, drift_b (весь цикл около 7 минут).

Открываем:
http://localhost:8000/metrics, http://localhost:9090/targets (airquality-model = UP), http://localhost:9090/graph
(airquality_f1_macro, airquality_feature_psi_max), http://localhost:9090/alerts, http://localhost:9093.
Ожидаемо: сначала алертов нет, примерно с 3-й минуты FeatureDriftHigh (дрейф A), примерно с 5-й минуты ModelF1Low (дрейф B); статусы Pending, затем Firing; в конце цикла алерты закрываются.
