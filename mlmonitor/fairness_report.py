"""Шаг 5: fairness. В датасете проекта нет атрибута «пол», поэтому защищаемой группой считаем комнату (room_id),
а дополнительно день недели и сезон: система должна одинаково хорошо работать для всех помещений и периодов.

Метрики по группам: accuracy, macro-F1, полнота опасных классов (TPR), доля ложных тревог (FPR), доля предсказаний
«опасно». Разрывы между группами: разность и отношение min/max (правило четырёх пятых: отношение < 0,8 считается
значимым неравенством), разность долей предсказаний «опасно» (demographic parity) и разность TPR (equal opportunity).

Запуск: poetry run python -m mlmonitor.fairness_report --phase normal, затем --phase drift_a и --phase drift_b
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def group_metrics(g: pd.DataFrame, danger: int) -> pd.Series:
    t, p = g["true_class"].to_numpy(), g["pred_class"].to_numpy()
    td, pd_ = t >= danger, p >= danger
    return pd.Series(
        {
            "n": len(g),
            "accuracy": (t == p).mean(),
            "f1_macro": f1_score(t, p, average="macro"),
            "danger_TPR": pd_[td].mean() if td.any() else np.nan,
            "danger_FPR": pd_[~td].mean() if (~td).any() else np.nan,
            "pred_danger_rate": pd_.mean(),
        }
    )


def disparity(tab: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in ["accuracy", "f1_macro", "danger_TPR", "pred_danger_rate"]:
        v = tab[m].dropna()
        ratio = v.min() / v.max() if v.max() > 0 else np.nan
        rows.append(
            {
                "metric": m,
                "worst_group": v.idxmin(),
                "best_group": v.idxmax(),
                "difference": v.max() - v.min(),
                "ratio_min_max": ratio,
                "fair_by_80%_rule": bool(ratio >= 0.8)
                if m != "pred_danger_rate"
                else bool(ratio >= 0.8),
            }
        )
    return pd.DataFrame(rows).round(4)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--log", default="mlmonitor/data/sim_log.csv")
    ap.add_argument("--phase", default="normal")
    ap.add_argument(
        "--danger", type=int, default=3, help="классы >= этого значения считаются опасными"
    )
    ap.add_argument("--out", default="mlmonitor/output")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.log)
    df = df[(df["phase"] == a.phase) & (df["pred_class"] >= 0)].copy()
    if df.empty:
        raise SystemExit("Нет строк с прогнозом для этой фазы")
    ts = pd.to_datetime(df["sim_time"])
    df["weekday"] = ts.dt.dayofweek.map(dict(enumerate(["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"])))
    df["season"] = ts.dt.month.map(
        lambda m: (
            "зима"
            if m in (12, 1, 2)
            else "весна"
            if m in (3, 4, 5)
            else "лето"
            if m in (6, 7, 8)
            else "осень"
        )
    )
    df["room"] = "room_" + df["room_id"].astype(str)
    md = [f"# Fairness: фаза «{a.phase}» ({len(df)} пакетов)", ""]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (key, title) in zip(
        axes, [("room", "по комнатам"), ("weekday", "по дням недели"), ("season", "по сезонам")]
    ):
        tab = (
            df.groupby(key)[["true_class", "pred_class"]]
            .apply(lambda g: group_metrics(g, a.danger))
            .round(4)
        )
        dis = disparity(tab)
        tab.to_csv(out / f"fairness_{a.phase}_{key}.csv", encoding="utf-8-sig")
        dis.to_csv(
            out / f"fairness_{a.phase}_{key}_disparity.csv", index=False, encoding="utf-8-sig"
        )
        print(f"\n=== {title} ===\n{tab.to_string()}\n{dis.to_string(index=False)}")
        md += [
            f"## {title}",
            "",
            tab.reset_index().to_string(index=False),
            "",
            dis.to_string(index=False),
            "",
        ]
        ax.bar(tab.index.astype(str), tab["f1_macro"], color="#2563eb")
        ax.set_title(f"macro-F1 {title}")
        ax.set_ylim(max(0, tab["f1_macro"].min() - 0.1), 1.0)
        ax.axhline(
            tab["f1_macro"].max() * 0.8, color="red", ls="--", lw=1, label="80 % от лучшей группы"
        )
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"fairness_{a.phase}.png", dpi=150)
    plt.close(fig)
    (out / f"fairness_{a.phase}.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
