# mlmonitor: имитация потока, дрейф, fairness, Prometheus

| Файл | Назначение |
|---|---|
| `simulator.py` | имитатор ESP: три кнопки (нормальный режим, дрейф A, дрейф B), данные за весь период за секунды (прогноз считает локальная модель; флаг `--send` отправляет пакеты на сервер), пишет `data/sim_log.csv` (фазы normal, drift_a, drift_b) |
| `drift_report.py` | дрейф: собственные PSI/KS и отчёт Evidently, экспорт CSV для `/monitoring/drift` |
| `fairness_report.py` | метрики по группам (комнаты, дни недели, сезоны), разрывы между группами |
| `f1_exporter.py` | экспорт F1, полноты опасных классов и PSI в Prometheus (порт 8000) |
| `prometheus/`, `docker-compose.monitoring.yml` | Prometheus и Alertmanager, правила алертов |

Зависимости: `poetry add --group monitoring evidently prometheus-client` (Flask, requests, pandas, scikit-learn, scipy, matplotlib уже есть в проекте).

Команды (из корня проекта):

```powershell
poetry run python -m mlmonitor.simulator --data data/air_quality_training_dataset_2.csv
poetry run python -m mlmonitor.drift_report --ref-phase normal --cur-phase drift_a
poetry run python -m mlmonitor.fairness_report --phase normal
poetry run python -m mlmonitor.fairness_report --phase drift_a
poetry run python -m mlmonitor.fairness_report --phase drift_b
poetry run python -m mlmonitor.f1_exporter
docker compose -f mlmonitor/docker-compose.monitoring.yml up -d
```
