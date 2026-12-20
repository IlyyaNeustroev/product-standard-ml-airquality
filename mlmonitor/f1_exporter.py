"""Шаг 6: экспорт качества модели в Prometheus.

Читает журнал потока mlmonitor/data/sim_log.csv (истинный класс и прогноз), каждые --interval секунд считает метрики
по последним --window пакетам и отдаёт их на http://localhost:8000/metrics:
  airquality_f1_macro, airquality_accuracy, airquality_danger_recall, airquality_f1_class{iaq_class},
  airquality_window_rows, airquality_feature_psi{feature}, airquality_feature_psi_max.
PSI считается относительно первых --baseline-rows пакетов (эталон работы датчиков).

Режим --replay: лог уже сгенерирован целиком, поэтому экспортёр «проигрывает» его по порядку (normal -> drift_a -> drift_b),
двигая окно на --step-rows строк каждые --interval секунд. Так в Prometheus видно, как метрики меняются во времени и срабатывают алерты.
С флагом --loop проигрывание начинается заново (алерты снова закрываются).

Запуск: poetry run python -m mlmonitor.f1_exporter --replay --loop
"""

import argparse
import time
from pathlib import Path

import pandas as pd
from prometheus_client import Gauge, start_http_server
from sklearn.metrics import accuracy_score, f1_score

from mlmonitor.drift_report import NOT_FEATURES, psi

F1 = Gauge("airquality_f1_macro", "macro-F1 прогноза iaq_class на последних пакетах")
ACC = Gauge("airquality_accuracy", "accuracy на последних пакетах")
REC = Gauge("airquality_danger_recall", "Полнота опасных классов (>= порога)")
F1C = Gauge("airquality_f1_class", "F1 по классам", ["iaq_class"])
ROWS = Gauge("airquality_window_rows", "Число пакетов в окне расчёта")
PSI = Gauge("airquality_feature_psi", "PSI признака относительно эталона", ["feature"])
PSI_MAX = Gauge("airquality_feature_psi_max", "Максимальный PSI среди признаков")


def update(
    log: Path, window: int, baseline_rows: int, danger: int, end: int | None = None
) -> tuple:
    """Обновляет метрики по окну, заканчивающемуся на строке end (None = конец лога). Возвращает (строк в логе, фаза последней строки)."""
    if not log.exists():
        return 0, ""
    df = pd.read_csv(log)
    df = df[df["pred_class"] >= 0].reset_index(drop=True)
    total = len(df)
    if total < max(50, baseline_rows // 10):
        return total, ""
    if end is not None:
        df = df.head(end)
    cur = df.tail(window)
    t, p = cur["true_class"], cur["pred_class"]
    F1.set(f1_score(t, p, average="macro"))
    ACC.set(accuracy_score(t, p))
    ROWS.set(len(cur))
    td = t >= danger
    REC.set(float((p[td] >= danger).mean()) if td.any() else 1.0)
    for c, v in zip(
        sorted(set(t) | set(p)), f1_score(t, p, average=None, labels=sorted(set(t) | set(p)))
    ):
        F1C.labels(iaq_class=str(c)).set(v)
    base = df.head(baseline_rows)
    feats = [
        c for c in df.columns if c not in NOT_FEATURES and pd.api.types.is_numeric_dtype(df[c])
    ]
    vals = []
    for f in feats:
        v = psi(base[f].to_numpy(float), cur[f].to_numpy(float))
        PSI.labels(feature=f).set(v)
        vals.append(v)
    PSI_MAX.set(max(vals) if vals else 0.0)
    return total, str(cur["phase"].iloc[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--log", default="mlmonitor/data/sim_log.csv")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--window", type=int, default=500)
    ap.add_argument("--baseline-rows", type=int, default=2000)
    ap.add_argument("--danger", type=int, default=3)
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument(
        "--replay", action="store_true", help="проигрывать лог по порядку, а не брать его конец"
    )
    ap.add_argument(
        "--step-rows",
        type=int,
        default=150,
        help="на сколько строк сдвигать окно за один шаг проигрывания",
    )
    ap.add_argument(
        "--loop", action="store_true", help="после конца лога начать проигрывание заново"
    )
    a = ap.parse_args()
    start_http_server(a.port)
    print(f"Метрики: http://localhost:{a.port}/metrics (окно {a.window} пакетов)", flush=True)
    cursor = a.baseline_rows
    while True:
        try:
            total, phase = update(
                Path(a.log), a.window, a.baseline_rows, a.danger, cursor if a.replay else None
            )
            if a.replay and total:
                print(
                    f"проиграно {min(cursor, total)} из {total} строк, фаза: {phase}, F1 = {F1._value.get():.3f}",
                    flush=True,
                )
                cursor += a.step_rows
                if cursor > total:
                    cursor = a.baseline_rows if a.loop else total
        except Exception as exc:
            print("Ошибка расчёта:", exc)
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
