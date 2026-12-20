"""Шаги 3-4: дрейф данных. Сравнивает эталонную фазу потока (normal) с фазой после дрейфа (drift).

1. Считает собственную статистику по каждому признаку: PSI, тест Колмогорова-Смирнова, сдвиг среднего в σ эталона.
2. Строит отчёт Evidently (DataDriftPreset) в HTML и JSON.
3. Экспортирует два CSV в data/, чтобы проверить тот же дрейф встроенной ручкой проекта POST /monitoring/drift.

Запуск: poetry run python -m mlmonitor.drift_report --ref-phase normal --cur-phase drift_a   (затем drift_b)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

NOT_FEATURES = {"sim_time", "phase", "true_class", "pred_class", "room_id", "date", "time"}
TARGETS = ["true_class", "pred_class"]


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # почти константа: считаем по уникальным значениям
        edges = np.unique(np.concatenate([ref, cur]))
        edges = np.append(edges, edges[-1] + 1)
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(ref, edges)[0] / len(ref)
    b = np.histogram(cur, edges)[0] / len(cur)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))


def own_stats(ref: pd.DataFrame, cur: pd.DataFrame, cols: list) -> pd.DataFrame:
    rows = []
    for c in cols:
        r, k = ref[c].dropna().to_numpy(float), cur[c].dropna().to_numpy(float)
        ks = stats.ks_2samp(r, k)
        p = psi(r, k)
        rows.append(
            {
                "column": c,
                "ref_mean": r.mean(),
                "cur_mean": k.mean(),
                "shift_in_sigma": (k.mean() - r.mean()) / (r.std() or 1.0),
                "KS": ks.statistic,
                "KS_pvalue": ks.pvalue,
                "PSI": p,
                "drift": bool(ks.pvalue < 0.05 and p > 0.2),
            }
        )
    return pd.DataFrame(rows).sort_values("PSI", ascending=False).round(4)


def evidently_report(ref: pd.DataFrame, cur: pd.DataFrame, out: Path) -> str:
    try:
        from evidently import Report  # Evidently >= 0.7
        from evidently.presets import DataDriftPreset

        snap = Report([DataDriftPreset()]).run(current_data=cur, reference_data=ref)
        snap.save_html(str(out / "evidently_drift.html"))
        (out / "evidently_drift.json").write_text(snap.json(), encoding="utf-8")
        return "evidently (новый API)"
    except ImportError:
        from evidently.metric_preset import DataDriftPreset  # Evidently <= 0.6
        from evidently.report import Report

        rep = Report(metrics=[DataDriftPreset()])
        rep.run(reference_data=ref, current_data=cur)
        rep.save_html(str(out / "evidently_drift.html"))
        rep.save_json(str(out / "evidently_drift.json"))
        return "evidently (старый API)"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--log", default="mlmonitor/data/sim_log.csv")
    ap.add_argument("--ref-phase", default="normal")
    ap.add_argument("--cur-phase", default="drift_a", help="drift_a или drift_b")
    ap.add_argument("--out", default="mlmonitor/output")
    ap.add_argument(
        "--export-dir",
        default="data",
        help="куда сохранить CSV для /monitoring/drift ('' = не сохранять)",
    )
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.log)
    ref, cur = df[df["phase"] == a.ref_phase], df[df["phase"] == a.cur_phase]
    if ref.empty or cur.empty:
        raise SystemExit(
            f"Нет данных для фаз {a.ref_phase}/{a.cur_phase}. Фазы в логе: {df['phase'].value_counts().to_dict()}"
        )
    cols = [c for c in df.columns if c not in NOT_FEATURES and pd.api.types.is_numeric_dtype(df[c])]
    res = own_stats(ref, cur, cols + TARGETS)
    res.to_csv(out / "drift_stats.csv", index=False, encoding="utf-8-sig")
    print(f"Эталон: {len(ref)} строк, текущие: {len(cur)} строк\n")
    print(res.to_string(index=False))
    drifted = res[res["drift"]]["column"].tolist()
    print(
        f"\nПризнаки с дрейфом (PSI > 0,2 и p < 0,05): {drifted}; доля: {len(drifted) / len(res):.0%}"
    )
    dist = (
        pd.concat(
            {
                "эталон": ref["true_class"].value_counts(normalize=True),
                "текущие": cur["true_class"].value_counts(normalize=True),
            },
            axis=1,
        )
        .fillna(0)
        .round(3)
    )
    print("\nРаспределение истинных классов:\n", dist.to_string())
    try:
        print(
            "\nОтчёт:",
            evidently_report(ref[cols + TARGETS], cur[cols + TARGETS], out),
            "->",
            out / "evidently_drift.html",
        )
    except Exception as exc:  # Evidently не установлен или несовместим
        print(
            f"\nEvidently пропущен ({type(exc).__name__}: {exc}); собственная статистика сохранена в {out / 'drift_stats.csv'}"
        )
    if a.export_dir:
        d = Path(a.export_dir)
        d.mkdir(parents=True, exist_ok=True)
        ref[cols].to_csv(d / "sim_reference.csv", index=False)
        cur[cols].to_csv(d / "sim_current.csv", index=False)
        print(f"CSV для POST /monitoring/drift: {d / 'sim_reference.csv'}, {d / 'sim_current.csv'}")


if __name__ == "__main__":
    main()
