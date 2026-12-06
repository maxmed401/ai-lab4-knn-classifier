#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Лабораторна робота №4.

Розпізнавання об'єктів за кількісними та якісними характеристиками
методом k найближчих сусідів (k-NN).

Предметна область: фрукти (яблуко, банан, апельсин).
Ознаки: маса (г), розмір (см), код якісної форми (1 - кругла,
2 - видовжена, 3 - цитрусова).

Залежності: лише стандартна бібліотека Python 3.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

STUDENT = "Кулинич Дмитро Андрійович"
GROUP = "КН-2528Б"
DISCIPLINE = "Системи штучного інтелекту"
WORK_TITLE = (
    "Лабораторна робота №4 — розпізнавання об'єктів "
    "за кількісними та якісними характеристиками (k-NN)"
)
TITLE_LINES = (
    "Лабораторна робота №4 — розпізнавання об'єктів",
    "за кількісними та якісними характеристиками (k-NN)",
)

DEFAULT_K = 3
EPS = 1e-9
SEP = "=" * 78
SUB = "-" * 78

FEATURE_NAMES = ("маса, г", "розмір, см", "форма (код)")
SHAPE_CODES = {1: "кругла", 2: "видовжена", 3: "цитрусова"}

DEFAULT_DATASET = Path(__file__).resolve().with_name("dataset.json")

# Еталони з методички — мусять відтворюватися без змін.
METHOD_ETALONS = (
    ("Яблуко", (150.0, 7.0, 1.0)),
    ("Банан", (120.0, 15.0, 2.0)),
    ("Апельсин", (200.0, 8.0, 3.0)),
)
METHOD_QUERY = (140.0, 6.0, 1.0)

# Демонстраційні об'єкти: основний з методички + два додаткові.
DEMO_QUERIES = (
    METHOD_QUERY,
    (128.0, 14.0, 2.0),
    (208.0, 9.0, 3.0),
)


# ---------------------------------------------------------------------------
# Модель даних
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Sample:
    """Один об'єкт датасету: три ознаки та мітка класу."""

    features: tuple[float, float, float]
    label: str


@dataclass(frozen=True)
class Neighbor:
    """Сусід із обчисленою відстанню та вагою голосу."""

    sample: Sample
    distance: float
    weight: float

    @property
    def exact_match(self) -> bool:
        return self.distance < EPS


@dataclass
class Result:
    """Результат класифікації одного об'єкта."""

    query: tuple[float, float, float]
    k_requested: int
    k_used: int
    normalized: bool
    neighbors: list[Neighbor]
    selected: list[Neighbor]
    votes: dict[str, float]
    prediction: str
    warning: str | None = None


# ---------------------------------------------------------------------------
# Читання датасету, відстань, нормалізація
# ---------------------------------------------------------------------------

def load_dataset(path: str | Path) -> list[Sample]:
    """Читає dataset.json у список Sample з перевіркою структури."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw.get("samples") if isinstance(raw, dict) else raw
    if not isinstance(items, list) or len(items) < 2:
        raise ValueError("датасет має містити список 'samples' щонайменше з 2 записів")

    samples: list[Sample] = []
    for number, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"запис {number}: очікується об'єкт з полями label і features")

        label = item.get("label")
        features = item.get("features")
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"запис {number}: некоректна або відсутня мітка класу 'label'")
        if not isinstance(features, list) or len(features) != 3:
            raise ValueError(f"запис {number}: 'features' має містити рівно 3 числа")

        try:
            vector = tuple(float(value) for value in features)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"запис {number}: ознаки мають бути числами") from exc

        samples.append(Sample(vector, label.strip()))  # type: ignore[arg-type]

    return samples


def euclidean(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Евклідова відстань: sqrt(sum((a_i - b_i)^2))."""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def normalization_params(samples: list[Sample]) -> tuple[list[float], list[float]]:
    """Середні та стандартні відхилення (генеральні) для z-score."""
    count = len(samples)
    means = [sum(s.features[i] for s in samples) / count for i in range(3)]
    stds = []
    for i in range(3):
        variance = sum((s.features[i] - means[i]) ** 2 for s in samples) / count
        stds.append(math.sqrt(variance) or 1.0)
    return means, stds


def zscore(
    vector: tuple[float, ...],
    means: list[float],
    stds: list[float],
) -> tuple[float, float, float]:
    """Масштабує ознаки: z = (x - mean) / std."""
    return tuple((vector[i] - means[i]) / stds[i] for i in range(3))  # type: ignore[return-value]


def shape_name(code: float) -> str:
    """Назва якісної ознаки за числовим кодом."""
    try:
        return SHAPE_CODES.get(int(code), "невідомий код")
    except (TypeError, ValueError):
        return "невідомий код"


def describe_object(vector: tuple[float, float, float]) -> str:
    """Людиночитний опис об'єкта для виводу."""
    return (
        f"маса={vector[0]:g} г, розмір={vector[1]:g} см, "
        f"форма={vector[2]:g} ({shape_name(vector[2])})"
    )


def format_features(vector: tuple[float, ...]) -> str:
    return f"({vector[0]:g}, {vector[1]:g}, {vector[2]:g})"


def format_weight(value: float) -> str:
    """Компактний формат ваги; для точного збігу (d = 0) вага велика."""
    if value >= 1e6:
        return f"{value:.3e}"
    return f"{value:.4f}"


# ---------------------------------------------------------------------------
# Алгоритм k найближчих сусідів
# ---------------------------------------------------------------------------

def classify(
    dataset: list[Sample],
    query: tuple[float, float, float],
    k: int = DEFAULT_K,
    normalize: bool = False,
) -> Result:
    """
    Класифікує об'єкт методом k-NN зі зваженим голосуванням (вага = 1/d).

    Якщо k перевищує кількість об'єктів датасету, k зменшується до їх
    кількості, а в результат додається попередження.
    """
    if k < 1:
        raise ValueError("k має бути цілим числом >= 1")
    if not dataset:
        raise ValueError("датасет порожній")

    warning = None
    k_used = k
    if k > len(dataset):
        warning = (
            f"k={k} перевищує кількість об'єктів датасету ({len(dataset)}); "
            f"k зменшено до {len(dataset)}"
        )
        k_used = len(dataset)

    if normalize:
        means, stds = normalization_params(dataset)
        scaled = [zscore(sample.features, means, stds) for sample in dataset]
        work_query = zscore(query, means, stds)
    else:
        scaled = [sample.features for sample in dataset]
        work_query = query

    neighbors = []
    for sample, vector in zip(dataset, scaled):
        distance = euclidean(work_query, vector)
        # Вага 1/d; для точного збігу (d = 0) використовуємо велику скінченну вагу.
        weight = 1.0 / max(distance, EPS)
        neighbors.append(Neighbor(sample, distance, weight))

    neighbors.sort(key=lambda n: (n.distance, n.sample.label))
    selected = neighbors[:k_used]

    votes: dict[str, float] = defaultdict(float)
    nearest_distance: dict[str, float] = {}
    for neighbor in selected:
        label = neighbor.sample.label
        votes[label] += neighbor.weight
        nearest_distance[label] = min(
            nearest_distance.get(label, math.inf), neighbor.distance
        )

    # Нічия розв'язується на користь класу з найближчим сусідом.
    prediction = max(
        votes,
        key=lambda label: (votes[label], -nearest_distance[label]),
    )

    return Result(
        query=query,
        k_requested=k,
        k_used=k_used,
        normalized=normalize,
        neighbors=neighbors,
        selected=selected,
        votes={label: sum_weight for label, sum_weight in sorted(
            votes.items(), key=lambda item: (-item[1], item[0])
        )},
        prediction=prediction,
        warning=warning,
    )


# ---------------------------------------------------------------------------
# Формування текстового виводу
# ---------------------------------------------------------------------------

def neighbors_table(rows: list[Neighbor]) -> list[str]:
    lines = [
        f"    {'№':<3}{'Клас':<10}{'Ознаки':<20}{'Відстань':>9}{'Вага 1/d':>11}",
        "    " + "-" * 57,
    ]
    for index, neighbor in enumerate(rows, start=1):
        lines.append(
            f"    {index:<3}{neighbor.sample.label:<10}"
            f"{format_features(neighbor.sample.features):<20}"
            f"{neighbor.distance:>9.4f}{format_weight(neighbor.weight):>11}"
        )
    return lines


def votes_lines(result: Result) -> list[str]:
    terms: dict[str, list[float]] = defaultdict(list)
    for neighbor in result.selected:
        terms[neighbor.sample.label].append(neighbor.weight)

    lines = ["    Зважене голосування (вага = 1/d):"]
    for label, total in result.votes.items():
        parts = " + ".join(format_weight(weight) for weight in terms[label])
        lines.append(
            f"      {label:<10}: {parts} = {format_weight(total)}"
        )
    return lines


def result_lines(result: Result) -> list[str]:
    lines = neighbors_table(result.selected)
    lines.append("")
    lines.extend(votes_lines(result))
    lines.append("")
    lines.append(f"    РЕЗУЛЬТАТ: {result.prediction}")
    return lines


def header_lines(dataset_path: Path, dataset: list[Sample], k: int,
                 normalize: bool) -> list[str]:
    counts = Counter(sample.label for sample in dataset)
    composition = ", ".join(f"{label} — {count}" for label, count in counts.items())
    mode = "увімкнено (z-score)" if normalize else "вимкнено (сирі ознаки)"
    return [
        SEP,
        f"  {TITLE_LINES[0]}",
        f"  {TITLE_LINES[1]}",
        SEP,
        f"  Студент     : {STUDENT}",
        f"  Група       : {GROUP}",
        f"  Дисципліна  : {DISCIPLINE}",
        f"  Датасет     : {dataset_path.name} ({len(dataset)} об'єктів: {composition})",
        f"  k           : {k}",
        f"  Нормалізація: {mode}",
        SUB,
    ]


def methodical_lines(dataset: list[Sample]) -> list[str]:
    """Таблиця відстаней до трьох еталонів з методички."""
    lines = [
        "[1] ЕТАЛОННИЙ ПРИКЛАД З МЕТОДИЧКИ",
        f"    Новий об'єкт: {describe_object(METHOD_QUERY)}",
        "",
        f"    {'Еталон':<12}{'Ознаки':<20}{'Відстань d':>12}",
        "    " + "-" * 44,
    ]
    best_label, best_distance = "", math.inf
    for label, features in METHOD_ETALONS:
        distance = euclidean(METHOD_QUERY, features)
        if distance < best_distance:
            best_label, best_distance = label, distance
        lines.append(
            f"    {label:<12}{format_features(features):<20}{distance:>12.4f}"
        )
    lines.append("")
    lines.append(
        f"    Мінімальна відстань d = {best_distance:.4f} -> {best_label} "
        "(правило найближчого еталона, k = 1)"
    )

    missing = [
        label for label, features in METHOD_ETALONS
        if not any(s.label == label and s.features == features for s in dataset)
    ]
    lines.append(
        "    Перевірка: усі три еталони присутні в dataset.json."
        if not missing
        else f"    УВАГА: у датасеті відсутні еталони: {', '.join(missing)}"
    )
    return lines


def k_overflow_lines(dataset: list[Sample], normalize: bool) -> tuple[list[str], dict]:
    request_k = 100
    result = classify(dataset, METHOD_QUERY, k=request_k, normalize=normalize)
    payload = {
        "k_requested": result.k_requested,
        "k_used": result.k_used,
        "warning": result.warning,
        "prediction": result.prediction,
        "votes": result.votes,
    }
    lines = [
        "[4] ОБРОБКА k > КІЛЬКОСТІ ОБ'ЄКТІВ",
        f"    Запитано k = {request_k}, у датасеті {len(dataset)} об'єктів.",
        f"    {result.warning}.",
        f"    Використано сусідів: {len(result.selected)}; результат: {result.prediction}",
    ]
    return lines, payload


# ---------------------------------------------------------------------------
# Демонстраційний режим
# ---------------------------------------------------------------------------

def run_demo(dataset_path: Path, dataset: list[Sample], k: int,
             normalize: bool, as_json: bool) -> dict:
    lines = header_lines(dataset_path, dataset, k, normalize)
    lines.append("")

    # [1] Еталонний приклад з методички (завжди на сирих ознаках).
    lines.extend(methodical_lines(dataset))
    lines.append("")

    # [2]-[3] Класифікація демонстраційних об'єктів за повним датасетом.
    demo_payload = []
    for index, query in enumerate(DEMO_QUERIES):
        if index == 0:
            lines.append("[2] k-NN ЗА ПОВНИМ ДАТАСЕТОМ (об'єкт з методички)")
        elif index == 1:
            lines.append("[3] ДОДАТКОВІ ТЕСТОВІ ОБ'ЄКТИ")
        result = classify(dataset, query, k=k, normalize=normalize)
        lines.append(f"    Новий об'єкт: {describe_object(query)}")
        if result.warning:
            lines.append(f"    УВАГА: {result.warning}")
        lines.append("")
        lines.extend(result_lines(result))
        lines.append("")

        demo_payload.append({
            "query": list(query),
            "k_requested": result.k_requested,
            "k_used": result.k_used,
            "normalize": result.normalized,
            "warning": result.warning,
            "neighbors": [
                {
                    "label": n.sample.label,
                    "features": list(n.sample.features),
                    "distance": round(n.distance, 6),
                    "weight": round(n.weight, 6),
                    "exact_match": n.exact_match,
                }
                for n in result.selected
            ],
            "votes": {label: round(value, 6) for label, value in result.votes.items()},
            "prediction": result.prediction,
        })

    # [4] Крайовий випадок k > N.
    overflow_text, overflow_payload = k_overflow_lines(dataset, normalize)
    lines.extend(overflow_text)
    lines.append("")

    # [5] Порівняння без нормалізації та з z-score.
    raw_result = classify(dataset, METHOD_QUERY, k=k, normalize=False)
    norm_result = classify(dataset, METHOD_QUERY, k=k, normalize=True)
    means, stds = normalization_params(dataset)
    lines.append("[5] ВПЛИВ НОРМАЛІЗАЦІЇ (z-score) НА ВІДСТАНІ")
    lines.append(
        "    Параметри: "
        + "; ".join(
            f"{FEATURE_NAMES[i]}: mean={means[i]:.4f}, std={stds[i]:.4f}"
            for i in range(3)
        )
    )
    lines.append(
        f"    Без нормалізації : {raw_result.prediction}, "
        f"найближчий сусід d={raw_result.selected[0].distance:.4f}"
    )
    lines.append(
        f"    З z-score        : {norm_result.prediction}, "
        f"найближчий сусід d={norm_result.selected[0].distance:.4f}"
    )
    orange = METHOD_ETALONS[2][1]
    squares = [(METHOD_QUERY[i] - orange[i]) ** 2 for i in range(3)]
    mass_share = 100.0 * squares[0] / sum(squares)
    lines.append(
        f"    Для Апельсина маса дає {mass_share:.1f}% квадрата відстані "
        f"(d={euclidean(METHOD_QUERY, orange):.4f}),"
    )
    lines.append("    тому без нормалізації маса домінує над розміром і формою.")
    lines.append("")

    # Підсумок.
    lines.append(SUB)
    lines.append("  ПІДСУМОК")
    for item, query in zip(demo_payload, DEMO_QUERIES):
        lines.append(f"    {format_features(query)} -> {item['prediction']}")
    lines.append(SEP)

    if not as_json:
        print("\n".join(lines))

    return {
        "student": STUDENT,
        "group": GROUP,
        "discipline": DISCIPLINE,
        "title": WORK_TITLE,
        "dataset": {
            "file": dataset_path.name,
            "size": len(dataset),
            "classes": dict(Counter(s.label for s in dataset)),
        },
        "k": k,
        "normalize": normalize,
        "methodical_example": {
            "query": list(METHOD_QUERY),
            "etalons": [
                {
                    "label": label,
                    "features": list(features),
                    "distance": round(euclidean(METHOD_QUERY, features), 4),
                }
                for label, features in METHOD_ETALONS
            ],
            "prediction": min(
                METHOD_ETALONS, key=lambda item: euclidean(METHOD_QUERY, item[1])
            )[0],
        },
        "demo": demo_payload,
        "k_overflow": overflow_payload,
        "normalization": {
            "mean": [round(value, 6) for value in means],
            "std": [round(value, 6) for value in stds],
            "raw_prediction": raw_result.prediction,
            "normalized_prediction": norm_result.prediction,
        },
    }


# ---------------------------------------------------------------------------
# Режим --predict
# ---------------------------------------------------------------------------

def run_predict(dataset_path: Path, dataset: list[Sample],
                query: tuple[float, float, float], k: int,
                normalize: bool, as_json: bool) -> dict:
    result = classify(dataset, query, k=k, normalize=normalize)

    payload = {
        "query": list(query),
        "k_requested": result.k_requested,
        "k_used": result.k_used,
        "normalize": result.normalized,
        "warning": result.warning,
        "neighbors": [
            {
                "label": n.sample.label,
                "features": list(n.sample.features),
                "distance": round(n.distance, 6),
                "weight": round(n.weight, 6),
                "exact_match": n.exact_match,
            }
            for n in result.selected
        ],
        "votes": {label: round(value, 6) for label, value in result.votes.items()},
        "prediction": result.prediction,
    }

    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return payload

    lines = header_lines(dataset_path, dataset, k, normalize)
    lines.extend([
        "",
        f"  Новий об'єкт: {describe_object(query)}",
        "",
    ])
    if result.warning:
        lines.append(f"    УВАГА: {result.warning}")
        lines.append("")
    lines.extend(result_lines(result))
    lines.append(SEP)
    print("\n".join(lines))
    return payload


# ---------------------------------------------------------------------------
# Точка входу
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="knn.py",
        description=(
            "ЛР №4: розпізнавання фруктів методом k найближчих сусідів "
            "(яблуко, банан, апельсин)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Приклади:\n"
            "  python knn.py --demo\n"
            "  python knn.py --predict 140 6 1 --k 3\n"
            "  python knn.py --predict 140 6 1 --normalize\n"
            "  python knn.py --demo --json\n"
        ),
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="показати таблицю відстаней і результати для трьох тестових об'єктів",
    )
    parser.add_argument(
        "--predict",
        nargs=3,
        type=float,
        metavar=("МАСА", "РОЗМІР", "ФОРМА"),
        help="класифікувати один об'єкт, наприклад: --predict 140 6 1",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_K,
        help=f"кількість найближчих сусідів (за замовчуванням {DEFAULT_K})",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="z-score нормалізація ознак за параметрами датасету",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="вивести результат у форматі JSON",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help=f"шлях до JSON-датасету (за замовчуванням {DEFAULT_DATASET.name})",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.k < 1:
        parser.error("--k має бути >= 1")

    try:
        dataset = load_dataset(args.dataset)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Помилка читання датасету: {exc}", file=sys.stderr)
        return 1

    try:
        if args.predict is not None:
            query = tuple(args.predict)
            if not (1 <= query[2] <= 3) or query[2] != int(query[2]):
                print(
                    "Попередження: код форми зазвичай 1, 2 або 3 "
                    "(1 — кругла, 2 — видовжена, 3 — цитрусова).",
                    file=sys.stderr,
                )
            payload = run_predict(
                args.dataset, dataset, query, args.k, args.normalize, args.as_json
            )
            return 0 if payload["prediction"] else 1

        # Без --predict працює демонстраційний режим (у т.ч. без аргументів).
        payload = run_demo(
            args.dataset, dataset, args.k, args.normalize, args.as_json
        )
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    except ValueError as exc:
        print(f"Помилка: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
