"""Упрощённый имитатор ESP32 для MLAIRQuality: три кнопки, данные за весь период генерируются сразу.

Кнопки веб-интерфейса (http://localhost:8050):
1. «Нормальный режим»: поток без отклонений, фаза normal (эталон для мониторинга).
2. «Дрейф A»: сдвиг признака (аналог «+5 лет к возрасту» из задания: температура +5 °C) и смена распределения
   классов iaq_class (больше плохих и аварийных). Фаза drift_a.
3. «Дрейф B»: старение датчиков газа MQ-135 и MQ-7: показания смещены, истинное качество воздуха прежнее.
   Фаза drift_b.

Как это работает
- Строки берутся из обучающего CSV, где известен истинный класс iaq_class; к значениям добавляется случайный разброс.
- Время ускорено: за один тик каждая комната отправляет по пакету, симулируемые часы сдвигаются на --step-min минут.
- По умолчанию пакеты уходят на POST /data веб-сервера (запись в PostgreSQL, ответ ML-сервиса) в --workers потоков;
  нужен запущенный сервер (docker compose up -d --build --wait).
- Режим --local: пакеты генерируются массивами, а прогноз считает обученная модель из artifacts/air_quality_model.joblib.
  Веб-сервер и БД не используются, весь период готов за секунды (запасной вариант, если сервер медленный).
- Каждый пакет и ответ модели пишутся в mlmonitor/data/sim_log.csv. Режимы можно запускать по очереди: часы
  продолжаются с того места, где остановился предыдущий режим. Кнопка «Сбросить» очищает лог и часы.

Запуск (из корня проекта): poetry run python -m mlmonitor.simulator --data data/air_quality_training_dataset_2.csv
"""

import argparse
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from flask import Flask, jsonify

META = {
    "room_id",
    "date",
    "time",
    "season",
    "weekday",
    "iaq_class",
    "iaq_proba",
    "packet_count",
    "id",
}
SKETCH_FIELDS = [
    "mq7",
    "mq135",
    "temp",
    "hum",
    "ky028_analog",
    "ky028_digital",
]  # поля реального скетча ESP
LOG_DIR = Path(__file__).resolve().parent / "data"

UI = """<!doctype html><html lang="ru"><meta charset="utf-8"><title>Имитатор ESP32</title>
<style>body{font-family:Segoe UI,Arial;margin:24px;max-width:1150px;color:#111}
.cards{display:flex;gap:14px;flex-wrap:wrap}.card{flex:1;min-width:320px;border:1px solid #cbd5e1;border-radius:10px;padding:14px}
.card h3{margin:0 0 6px}.card p{font-size:13px;margin:6px 0;color:#334155}
button{padding:10px 18px;border:0;border-radius:8px;color:#fff;font-size:15px;cursor:pointer}
.n{background:#15803d}.a{background:#b45309}.b{background:#b91c1c}.r{background:#475569;padding:6px 12px;font-size:13px}
button:disabled{opacity:.4;cursor:not-allowed}table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ccc;padding:3px 8px}
.bar{height:16px;background:#e2e8f0;border-radius:8px;overflow:hidden}.bar div{height:100%;background:#2563eb;width:0}
.bad{color:#b91c1c}.ok{color:#15803d}</style>
<h2>Имитатор ESP32: поток данных для MLAIRQuality</h2>
<p id=info style="font-size:13px"></p>
<div class=cards>
<div class=card><h3>1. Нормальный режим</h3>
<p>Показания датчиков распределены так же, как в обучающем наборе, с небольшим случайным разбросом. Распределение классов
как в датасете. Это эталон («как должна работать система»): на нём считаются F1 и эталонные распределения для сравнения с дрейфом.</p>
<p id=d_normal></p><button class=n id=b_normal onclick="run('normal')">Запустить нормальный режим</button></div>
<div class=card><h3>2. Дрейф A: сдвиг признака и классов</h3>
<p>Аналог задания «возраст +5 лет»: температура всех комнат смещена на +5 °C, а доли классов изменены (больше плохого и
аварийного воздуха). Датчики исправны, поэтому меняется входное распределение и распределение целевых классов.</p>
<p id=d_drift_a></p><button class=a id=b_drift_a onclick="run('drift_a')">Запустить дрейф A</button></div>
<div class=card><h3>3. Дрейф B: старение датчиков</h3>
<p>Датчики газа MQ-135 и MQ-7 «уплывают»: показания завышены, а реальное качество воздуха прежнее. Модель получает
искажённые входы, и её F1 падает. Именно этот режим вызывает срабатывание алерта.</p>
<p id=d_drift_b></p><button class=b id=b_drift_b onclick="run('drift_b')">Запустить дрейф B</button></div>
</div>
<fieldset style="margin-top:14px;border-radius:8px"><legend>Ход выполнения</legend><div id=st></div>
<div class=bar style="margin:8px 0"><div id=pb></div></div>
<button class=r onclick="reset()">Сбросить лог и часы</button></fieldset>
<fieldset style="border-radius:8px"><legend>Итоги запусков</legend><div id=hist></div></fieldset>
<script>
async function run(m){const r=await fetch('/api/run/'+m,{method:'POST'});const j=await r.json();if(!j.ok)alert(j.message)}
async function reset(){if(confirm('Удалить лог и сбросить часы?'))await fetch('/api/reset',{method:'POST'})}
async function tick(){const s=await (await fetch('/api/state')).json();
info.innerHTML=`Прогноз: <b>${s.target}</b> | комнат: ${s.rooms} | шаг времени: ${s.step} мин | потоков отправки: ${s.workers}`;
for(const m of ['normal','drift_a','drift_b']){const c=s.modes[m];document.getElementById('d_'+m).innerHTML=
`<b>${c.days} сут.</b> ≈ ${c.packets.toLocaleString()} пакетов. ${c.what}`;document.getElementById('b_'+m).disabled=s.running;}
st.innerHTML=s.running?`Выполняется: <b>${s.mode}</b>, отправлено ${s.done.toLocaleString()} из ${s.total.toLocaleString()}, ${s.speed} пакетов/с, ошибок: <span class=${s.errors?'bad':'ok'}>${s.errors}</span>`:
`Ожидание запуска. Симулируемое время: <b>${s.sim_time}</b>, всего пакетов в логе: <b>${s.sent_total.toLocaleString()}</b>${s.last_error?'<br><span class=bad>Последняя ошибка: '+s.last_error+'</span>':''}`;
pb.style.width=(s.total?100*s.done/s.total:0)+'%';
let h='<table><tr><th>режим</th><th>период</th><th>пакетов</th><th>ошибок</th><th>точность модели</th><th>истинные классы</th><th>прогноз</th><th>время, с</th></tr>';
for(const r of s.history)h+=`<tr><td>${r.mode}</td><td>${r.period}</td><td>${r.packets}</td><td>${r.errors}</td><td>${r.accuracy===null?'—':(r.accuracy*100).toFixed(1)+' %'}</td><td>${JSON.stringify(r.true_dist)}</td><td>${JSON.stringify(r.pred_dist)}</td><td>${r.seconds}</td></tr>`;
hist.innerHTML=h+'</table>';}
setInterval(tick,1000);tick();
</script></html>"""


def parse_shifts(spec: str) -> dict:
    """'temp=+5; mq135=+1.5s' -> {'temp': ('abs', 5.0), 'mq135': ('sigma', 1.5)} (суффикс s = в σ обучающих данных)."""
    out = {}
    for part in filter(None, (p.strip() for p in spec.replace(",", ";").split(";"))):
        name, val = part.split("=")
        val = val.strip()
        out[name.strip()] = ("sigma", float(val[:-1])) if val.endswith("s") else ("abs", float(val))
    return out


class Simulator:
    def __init__(self, a):
        df = pd.read_csv(a.data)
        if a.label not in df.columns:
            raise SystemExit(f"В {a.data} нет столбца {a.label}; укажите --label")
        df = df.dropna(subset=[a.label]).reset_index(drop=True)
        feats = [c for c in df.columns if c not in META and pd.api.types.is_numeric_dtype(df[c])]
        self.features = [c for c in feats if c in SKETCH_FIELDS] if a.sketch_only else feats
        self.all_num = [
            c for c in df.columns if c != a.label and pd.api.types.is_numeric_dtype(df[c])
        ]
        self.X_all = df[self.all_num].to_numpy(float)
        self.fidx = [self.all_num.index(f) for f in self.features]
        self.X = df[self.features].to_numpy(float)
        self.y = df[a.label].astype(int).to_numpy()
        self.std = np.nan_to_num(self.X.std(axis=0))
        self.classes = sorted(set(self.y))
        self.by_class = {c: np.flatnonzero(self.y == c) for c in self.classes}
        self.base_w = np.array([len(self.by_class[c]) for c in self.classes], float)
        k = len(self.classes)
        self.shift_w = (
            np.array([0.5, 0.5, 1, 1, 2, 3], float) if k == 6 else np.linspace(0.5, 3.0, k)
        )
        self.args, self.rng = a, np.random.default_rng(a.seed)
        self.model, self.model_cols = None, []
        if not a.send and not a.dry_run:
            self.model = joblib.load(a.model)
            self.model_cols = list(getattr(self.model, "feature_names_in_", []))
            if not self.model_cols:
                from airquality.constants import FEATURE_COLUMNS

                self.model_cols = list(FEATURE_COLUMNS)
            lost = [c for c in self.model_cols if c not in self.all_num]
            if lost:
                print(f"Предупреждение: признаков модели нет в CSV и они будут пустыми: {lost}")
        self.session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=a.workers, pool_maxsize=a.workers)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
        self.lock = threading.Lock()
        # сценарии: сдвиги признаков и веса классов
        self.scen = {
            "normal": {
                "shifts": {},
                "weights": None,
                "days": a.normal_days,
                "phase": "normal",
                "what": "Данные без отклонений, классы как в датасете.",
            },
            "drift_a": {
                "shifts": self._ok(parse_shifts(a.drift_a)),
                "weights": self.shift_w,
                "days": a.drift_days,
                "phase": "drift_a",
                "what": f"Сдвиг признаков: {a.drift_a}; веса классов {np.round(self.shift_w, 2).tolist()}.",
            },
            "drift_b": {
                "shifts": self._ok(parse_shifts(a.drift_b)),
                "weights": None,
                "days": a.drift_days,
                "phase": "drift_b",
                "what": f"Смещение датчиков: {a.drift_b} (s = в стандартных отклонениях обучающих данных).",
            },
        }
        self.cols = (
            ["sim_time", "phase", "true_class", "pred_class"]
            + self.features
            + ["room_id", "date", "time"]
        )
        self.running, self.mode, self.done, self.total, self.speed = False, "", 0, 0, 0
        self.errors, self.last_error, self.history = 0, "", []
        self.reset()

    def _ok(self, shifts: dict) -> dict:
        bad = [f for f in shifts if f not in self.features]
        if bad:
            raise SystemExit(f"Признаки {bad} отсутствуют в данных. Доступные: {self.features}")
        return shifts

    def reset(self):
        with self.lock:
            self.sim_time = datetime.fromisoformat(self.args.start)
            self.sent_total, self.history, self.errors, self.last_error = 0, [], 0, ""
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.log_path = LOG_DIR / "sim_log.csv"
        self.log_path.unlink(missing_ok=True)

    def generate(self, sc: dict, ticks: int, t0: datetime):
        """Пакеты для ticks тиков сразу (массивами): истинные классы, значения признаков, времена, комнаты."""
        a = self.args
        n = ticks * a.rooms
        w = sc["weights"] if sc["weights"] is not None else self.base_w
        cls = self.rng.choice(self.classes, size=n, p=w / w.sum())
        idx = np.empty(n, int)
        for c in self.classes:
            m = cls == c
            idx[m] = self.rng.choice(self.by_class[c], size=int(m.sum()))
        base = self.X_all[idx].copy()
        V = base[:, self.fidx] + self.rng.normal(0, a.jitter, (n, len(self.features))) * self.std
        for f, (kind, val) in sc["shifts"].items():
            j = self.features.index(f)
            V[:, j] += val * self.std[j] if kind == "sigma" else val
        for j, f in enumerate(self.features):
            if f == "hum":
                V[:, j] = np.clip(V[:, j], 0, 100)
            elif f.startswith(("mq", "ky028_analog", "ens", "pm")):
                V[:, j] = np.maximum(V[:, j], 0)
            V[:, j] = np.rint(V[:, j]) if f.startswith(("mq", "ky028")) else np.round(V[:, j], 2)
            if f == "ky028_digital":
                V[:, j] = (V[:, j] >= 1).astype(int)
        base[:, self.fidx] = V
        times = [
            t0 + timedelta(minutes=a.step_min * i) for i in range(ticks) for _ in range(a.rooms)
        ]
        rooms = np.tile(np.arange(1, a.rooms + 1), ticks)
        return cls, V, base, times, rooms

    def predict_local(self, base: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(base, columns=self.all_num).reindex(columns=self.model_cols)
        return np.asarray(self.model.predict(df)).astype(int)

    def send(self, pay: dict) -> int:
        for attempt in range(3):  # до трёх попыток на пакет
            try:
                r = self.session.post(self.args.target, json=pay, timeout=15)
                r.raise_for_status()
                return int(r.json().get("iaq_class", -1))
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"[:200]
                time.sleep(0.05 * (attempt + 1))
        with self.lock:
            self.errors += 1
            self.last_error = err
        return -2

    def run_mode(self, mode: str):
        sc, a = self.scen[mode], self.args
        ticks = sc["days"] * 1440 // a.step_min
        with self.lock:
            self.running, self.mode, self.done, self.total, self.errors = (
                True,
                mode,
                0,
                ticks * a.rooms,
                0,
            )
        t_start, t_begin = time.time(), self.sim_time
        t_dist, p_dist, hits, valid = Counter(), Counter(), 0, 0
        new_file = not self.log_path.exists() or self.log_path.stat().st_size == 0
        try:
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                for c0 in range(0, ticks, 500):
                    k = min(500, ticks - c0)
                    cls, V, base, times, rooms = self.generate(sc, k, self.sim_time)
                    self.sim_time += timedelta(minutes=a.step_min * k)
                    pays = [
                        {
                            **{
                                f: (int(v) if f.startswith(("mq", "ky028")) else float(v))
                                for f, v in zip(self.features, row)
                            },
                            "room_id": int(r),
                            "date": f"{t:%Y-%m-%d}",
                            "time": f"{t:%H:%M:%S}",
                        }
                        for row, r, t in zip(V, rooms, times)
                    ]
                    if a.dry_run:
                        preds = np.full(len(cls), -1)
                    elif a.send:
                        preds = np.array(list(pool.map(self.send, pays)))
                    else:
                        preds = self.predict_local(base)
                    out = pd.DataFrame(pays)[self.features + ["room_id", "date", "time"]]
                    out.insert(0, "pred_class", preds)
                    out.insert(0, "true_class", cls)
                    out.insert(0, "phase", sc["phase"])
                    out.insert(0, "sim_time", [f"{t:%Y-%m-%d %H:%M:%S}" for t in times])
                    out.to_csv(self.log_path, mode="a", header=new_file, index=False)
                    new_file = False
                    t_dist.update(cls.tolist())
                    p_dist.update(preds.tolist())
                    ok = preds >= 0
                    valid += int(ok.sum())
                    hits += int((preds[ok] == cls[ok]).sum())
                    with self.lock:
                        self.done += len(cls)
                        self.sent_total += len(cls)
                        self.speed = int(self.done / max(time.time() - t_start, 1e-6))
        except Exception as exc:
            with self.lock:
                self.last_error = f"{type(exc).__name__}: {exc}"[:300]
        finally:
            with self.lock:
                self.history.append(
                    {
                        "mode": mode,
                        "period": f"{t_begin:%Y-%m-%d} … {self.sim_time:%Y-%m-%d}",
                        "packets": self.done,
                        "errors": self.errors,
                        "accuracy": (hits / valid) if valid else None,
                        "true_dist": dict(sorted(t_dist.items())),
                        "pred_dist": dict(sorted(p_dist.items())),
                        "seconds": round(time.time() - t_start, 1),
                    }
                )
                self.running = False

    def start(self, mode: str):
        if self.running:
            return False, "Уже выполняется другой режим"
        if mode not in self.scen:
            return False, "Неизвестный режим"
        threading.Thread(target=self.run_mode, args=(mode,), daemon=True).start()
        return True, "ok"

    def state(self) -> dict:
        a = self.args
        with self.lock:
            modes = {
                m: {
                    "days": s["days"],
                    "packets": s["days"] * 1440 // a.step_min * a.rooms,
                    "what": s["what"],
                }
                for m, s in self.scen.items()
            }
            return {
                "target": a.target if a.send else "локальная модель (без сервера)",
                "rooms": a.rooms,
                "step": a.step_min,
                "workers": a.workers,
                "modes": modes,
                "running": self.running,
                "mode": self.mode,
                "done": self.done,
                "total": self.total,
                "speed": self.speed,
                "errors": self.errors,
                "last_error": self.last_error,
                "sim_time": self.sim_time.strftime("%Y-%m-%d %H:%M"),
                "sent_total": self.sent_total,
                "history": list(self.history),
            }


def create_app(sim: Simulator) -> Flask:
    app = Flask(__name__)
    app.add_url_rule("/", "ui", lambda: UI)
    app.add_url_rule("/api/state", "state", lambda: jsonify(sim.state()))

    @app.post("/api/run/<mode>")
    def run(mode):
        ok, msg = sim.start(mode)
        return jsonify(ok=ok, message=msg)

    @app.post("/api/reset")
    def reset():
        if not sim.running:
            sim.reset()
        return jsonify(ok=True)

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="обучающий CSV с истинным классом")
    ap.add_argument(
        "--target", default="http://localhost:5000/data", help="адрес POST /data веб-сервера"
    )
    ap.add_argument("--label", default="iaq_class")
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--rooms", type=int, default=5)
    ap.add_argument(
        "--step-min", type=int, default=30, help="шаг симулируемого времени между тиками, минут"
    )
    ap.add_argument("--normal-days", type=int, default=30)
    ap.add_argument("--drift-days", type=int, default=15)
    ap.add_argument("--start", default="2026-01-01")
    ap.add_argument("--jitter", type=float, default=0.05, help="разброс как доля σ признака")
    ap.add_argument("--workers", type=int, default=64, help="потоков отправки")
    ap.add_argument(
        "--drift-a",
        default="temp=+5",
        help="сдвиг признаков в дрейфе A (абсолютные единицы, суффикс s = в σ)",
    )
    ap.add_argument("--drift-b", default="mq135=+1.5s; mq7=+1s", help="сдвиг признаков в дрейфе B")
    ap.add_argument(
        "--local",
        action="store_true",
        help="не использовать сервер: прогноз считает локальная модель (очень быстро, без записи в БД)",
    )
    ap.add_argument(
        "--model",
        default="artifacts/air_quality_model.joblib",
        help="файл модели для режима --local",
    )
    ap.add_argument(
        "--sketch-only", action="store_true", help="слать только 6 полей реального скетча ESP"
    )
    ap.add_argument(
        "--dry-run", action="store_true", help="не отправлять на сервер (проверка интерфейса)"
    )
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    a.send = not a.local
    sim = Simulator(a)
    print(f"Признаки в пакете: {sim.features}\nИнтерфейс: http://localhost:{a.port}")
    create_app(sim).run(host="0.0.0.0", port=a.port, threaded=True)


if __name__ == "__main__":
    main()
