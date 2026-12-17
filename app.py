import pickle
import random
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request
from sklearn.metrics import silhouette_score

from climate import climate_bp
from data_gen import generate_batch, random_batch_size

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "meteo.db"
MODEL_PATH = BASE_DIR / "model.pkl"

app = Flask(__name__)
app.register_blueprint(climate_bp, url_prefix="/api")


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def add_new_batch(n=None):
    """Генерация и запись в таблицу history новых показаний метеостанции.
    Студент может вызвать её из /api/train, чтобы сымитировать работу станции.
    Возвращает список добавленных строк (Temperature, Humidity).
    """
    if n is None:
        n = random_batch_size()
    rows = generate_batch(n)
    conn = get_db()
    cur = conn.cursor()
    cur.executemany(
        "INSERT INTO history (Temperature, Humidity) VALUES (?, ?)", rows
    )
    conn.commit()
    conn.close()
    return rows


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/train", methods=["POST"])
def api_train():
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    current_version = "unknown"

    try:
        # 1. Загружаем текущую модель и её версию
        with open(MODEL_PATH, "rb") as f:
            payload = pickle.load(f)

        model = payload["model"]
        version = int(payload.get("version", 1))
        current_version = f"v{version}"

        # 2. Генерируем новую порцию данных и сохраняем в SQLite
        new_rows = add_new_batch()

        # 3. Загружаем данные из SQLite для дообучения и расчёта метрик
        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT Temperature, Humidity FROM history")
        all_rows = cur.fetchall()
        conn.close()

        X_new = np.array(new_rows, dtype=float)
        X_all = np.array([(r["Temperature"], r["Humidity"]) for r in all_rows], dtype=float)

        # 4. Дообучаем модель на новой порции (не обучаем заново!)
        model.partial_fit(X_new)

        # 5. Считаем метрики качества на актуальных данных
        labels = model.predict(X_all)
        inertia = round(float(model.inertia_), 2)
        silhouette = round(float(silhouette_score(X_all, labels)), 4)

        # 6. Обновляем версию и сохраняем модель обратно в model.pkl
        new_version = version + 1
        version_str = f"v{new_version}"
        with open(MODEL_PATH, "wb") as f:
            pickle.dump({"model": model, "version": new_version}, f)

        # 7. Записываем успешный результат в training_logs
        conn = get_db()
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO training_logs (timestamp, model_version, status, inertia, silhouette)
            VALUES (?, ?, ?, ?, ?)
            """,
            (now_str, version_str, "success", inertia, silhouette),
        )
        conn.commit()
        conn.close()

        return jsonify({
            "status": "success",
            "timestamp": now_str,
            "model_version": version_str,
            "inertia": inertia,
            "silhouette": silhouette,
            "added_rows": len(new_rows),
        })

    except Exception as e:
        # Базовая обработка ошибок с записью статуса error в журнал обучения
        try:
            conn = get_db()
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO training_logs (timestamp, model_version, status, inertia, silhouette)
                VALUES (?, ?, ?, ?, ?)
                """,
                (now_str, current_version, f"error: {e}", None, None),
            )
            conn.commit()
            conn.close()
        except Exception:
            pass

        return jsonify({"status": "error", "error": str(e)}), 500


@app.route("/api/training_logs", methods=["GET"])
def api_training_logs():
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, timestamp, model_version, status, inertia, silhouette
        FROM training_logs
        ORDER BY id DESC
        LIMIT 20
        """
    )
    rows = cur.fetchall()
    conn.close()

    logs = [dict(row) for row in rows]
    return jsonify(logs)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
