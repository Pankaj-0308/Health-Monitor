"""
Generate synthetic training data: HR, BP, body temperature (Celsius) with multi-class labels.
Labels = possible conditions: 0=normal, 1=hypertension, 2=fever, 3=tachycardia,
4=hypertensive_crisis, 5=possible_infection (fever + high HR).
Uses more data for better model accuracy.
"""
from __future__ import annotations

import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

random.seed(42)

# Normal ranges (healthy adults)
HR_NORMAL_LO, HR_NORMAL_HI = 58, 92
SYS_NORMAL_LO, SYS_NORMAL_HI = 108, 128
DIA_NORMAL_LO, DIA_NORMAL_HI = 68, 84
TEMP_NORMAL_LO, TEMP_NORMAL_HI = 36.2, 37.2

INTERVAL_MINUTES = 15
READINGS_PER_DAY = (24 * 60) // INTERVAL_MINUTES
DAYS_PER_USER = 150
NUM_USERS = 50

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_FILE = OUTPUT_DIR / "vitals_labeled.csv"

# Condition labels
LABEL_NORMAL = 0
LABEL_HYPERTENSION = 1
LABEL_FEVER = 2
LABEL_TACHYCARDIA = 3
LABEL_HYPERTENSIVE_CRISIS = 4
LABEL_POSSIBLE_INFECTION = 5


def _ts_at(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def _normal_hr() -> float:
    return round(random.uniform(HR_NORMAL_LO, HR_NORMAL_HI), 1)


def _normal_bp() -> tuple[float, float]:
    s = round(random.uniform(SYS_NORMAL_LO, SYS_NORMAL_HI), 1)
    d = round(random.uniform(DIA_NORMAL_LO, DIA_NORMAL_HI), 1)
    return s, d


def _normal_temp() -> float:
    return round(random.uniform(TEMP_NORMAL_LO, TEMP_NORMAL_HI), 1)


def _hypertension_bp() -> tuple[float, float]:
    return (round(random.uniform(138, 158), 1), round(random.uniform(88, 98), 1))


def _crisis_bp() -> tuple[float, float]:
    return (round(random.uniform(175, 200), 1), round(random.uniform(100, 118), 1))


def _fever_temp() -> float:
    return round(random.uniform(37.8, 39.2), 1)


def _tachycardia_hr() -> float:
    return round(random.uniform(102, 128), 1)


def generate_user_series(user_id: str, start: datetime, num_days: int) -> list[dict]:
    n_readings = num_days * READINGS_PER_DAY
    rows: list[dict] = []
    # Segment types: (start_idx, length, label)
    segments: list[tuple[int, int, int]] = []

    # Normal baseline; inject condition segments (~8–20% of time in conditions)
    num_segments = random.randint(12, 25)
    for _ in range(num_segments):
        length = random.randint(4, 32)
        start_idx = random.randint(0, max(0, n_readings - length))
        # Weight: mostly normal, then hypertension, fever, tachycardia, crisis, infection
        r = random.random()
        if r < 0.50:
            label = LABEL_NORMAL
        elif r < 0.70:
            label = LABEL_HYPERTENSION
        elif r < 0.82:
            label = LABEL_FEVER
        elif r < 0.90:
            label = LABEL_TACHYCARDIA
        elif r < 0.95:
            label = LABEL_HYPERTENSIVE_CRISIS
        else:
            label = LABEL_POSSIBLE_INFECTION
        segments.append((start_idx, length, label))

    # Merge overlapping: keep max label in overlap
    segments.sort(key=lambda x: x[0])
    merged: list[tuple[int, int, int]] = []
    for s, l, lab in segments:
        if merged and s <= merged[-1][0] + merged[-1][1]:
            prev_s, prev_l, prev_lab = merged[-1]
            end_prev = prev_s + prev_l
            merged[-1] = (prev_s, max(prev_l, (s + l) - prev_s), max(prev_lab, lab))
        else:
            merged.append((s, l, lab))

    # Build label per reading index
    label_at: dict[int, int] = {}
    for start_idx, length, lab in merged:
        for i in range(start_idx, min(start_idx + length, n_readings)):
            label_at[i] = max(label_at.get(i, 0), lab)

    for i in range(n_readings):
        dt = start + timedelta(minutes=INTERVAL_MINUTES * i)
        ts = _ts_at(dt)
        lab = label_at.get(i, LABEL_NORMAL)

        if lab == LABEL_NORMAL:
            hr = _normal_hr()
            sys, dia = _normal_bp()
            temp = _normal_temp()
        elif lab == LABEL_HYPERTENSION:
            hr = _normal_hr()
            sys, dia = _hypertension_bp()
            temp = _normal_temp()
        elif lab == LABEL_FEVER:
            hr = round(random.uniform(78, 98), 1)
            sys, dia = _normal_bp()
            temp = _fever_temp()
        elif lab == LABEL_TACHYCARDIA:
            hr = _tachycardia_hr()
            sys, dia = _normal_bp()
            temp = _normal_temp()
        elif lab == LABEL_HYPERTENSIVE_CRISIS:
            hr = round(random.uniform(88, 115), 1)
            sys, dia = _crisis_bp()
            temp = _normal_temp()
        else:  # LABEL_POSSIBLE_INFECTION
            hr = _tachycardia_hr()
            sys, dia = _normal_bp()
            temp = _fever_temp()

        rows.append({
            "user_id": user_id,
            "timestamp_ms": ts,
            "heart_rate": hr,
            "systolic": sys,
            "diastolic": dia,
            "temperature_celsius": temp,
            "label": lab,
        })

    return rows


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    start = datetime(2020, 1, 1, 0, 0, 0)

    all_rows: list[dict] = []
    for u in range(NUM_USERS):
        user_id = f"user_{u:03d}"
        rows = generate_user_series(user_id, start, DAYS_PER_USER)
        all_rows.extend(rows)

    fieldnames = ["user_id", "timestamp_ms", "heart_rate", "systolic", "diastolic", "temperature_celsius", "label"]
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)

    print(f"Wrote {len(all_rows)} rows to {OUTPUT_FILE}")
    from collections import Counter
    c = Counter(r["label"] for r in all_rows)
    for k in sorted(c.keys()):
        names = ["normal", "hypertension", "fever", "tachycardia", "hypertensive_crisis", "possible_infection"]
        print(f"  Label {k} ({names[k] if k < len(names) else '?'}): {c[k]}")


if __name__ == "__main__":
    main()
