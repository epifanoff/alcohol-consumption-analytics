# -*- coding: utf-8 -*-
"""
Строит два графика потребления алкоголя на душу населения (15+) за 2010-2026:
  1) ВОЗ: общее потребление (записанный + незаписанный), SDG 3.5.2, 3-летнее среднее,
     факт 2010-2023 (SA_0000001688) + официальный прогноз ВОЗ 2024-2026 (SA_0000001818).
  2) WHO GHO: записанное потребление, ежегодные данные 2010-2024 (SA_0000001400);
     за 2025-2026 официальных данных нет.

Данные скачиваются из WHO Global Health Observatory OData API.
Запуск: python build_charts.py
"""
from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib import font_manager
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
RAW_DIR = BASE / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

API = "https://ghoapi.azureedge.net/api"
SOURCES = {
    "1688": {
        "code": "SA_0000001688",
        "name": "Alcohol, total per capita (15+) consumption (in litres of pure alcohol) (SDG Indicator 3.5.2), three-year average",
        "url": f"{API}/SA_0000001688",
    },
    "1818": {
        "code": "SA_0000001818",
        "name": "Alcohol, total (recorded + unrecorded) per capita (15+) consumption, projections",
        "url": f"{API}/SA_0000001818",
    },
    "1400": {
        "code": "SA_0000001400",
        "name": "Alcohol, recorded per capita (15+) consumption (in litres of pure alcohol), by beverage type",
        "url": f"{API}/SA_0000001400",
    },
}
LINKS = {
    "gho_theme": "https://www.who.int/data/gho/data/themes/global-information-system-on-alcohol-and-health",
    "who_report_2024": "https://www.who.int/publications/i/item/9789240096745",
    "api_1688": f"{API}/SA_0000001688",
    "api_1818": f"{API}/SA_0000001818",
    "api_1400": f"{API}/SA_0000001400",
    "rus_1688": f"{API}/SA_0000001688?$filter=SpatialDim%20eq%20%27RUS%27",
    "rus_1818": f"{API}/SA_0000001818?$filter=SpatialDim%20eq%20%27RUS%27",
    "rus_1400": f"{API}/SA_0000001400?$filter=SpatialDim%20eq%20%27RUS%27%20and%20Dim1%20eq%20%27ALCOHOLTYPE_SA_TOTAL%27",
}

RU_NAMES = {
    "ROU": "Румыния",
    "GEO": "Грузия",
    "LVA": "Латвия",
    "PRT": "Португалия",
    "CZE": "Чехия",
    "BGR": "Болгария",
    "MDA": "Молдова",
    "CMR": "Камерун",
    "ESP": "Испания",
    "LCA": "Сент-Люсия",
    "RUS": "Россия",
    "EST": "Эстония",
    "COK": "Острова Кука",
    "AUT": "Австрия",
    "DEU": "Германия",
    "LAO": "Лаос",
    "POL": "Польша",
    "LTU": "Литва",
    "BLR": "Беларусь",
    "FRA": "Франция",
    "FIN": "Финляндия",
    "HUN": "Венгрия",
    "MNG": "Монголия",
    "BEL": "Бельгия",
    "AND": "Андорра",
    "IRL": "Ирландия",
    "SVN": "Словения",
    "AUS": "Австралия",
    "LUX": "Люксембург",
    "HRV": "Хорватия",
    "SYC": "Сейшелы",
    "UGA": "Уганда",
}

# ---------------------------------------------------------------------------
# Загрузка данных
# ---------------------------------------------------------------------------

def fetch_json(url: str, cache_name: str) -> dict:
    """GET JSON с кэшированием в data/raw (кэш обновляется при каждом запуске)."""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    (RAW_DIR / cache_name).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def gho(code: str, filter_str: str | None = None, cache_name: str | None = None) -> list[dict]:
    url = f"{API}/{code}"
    if filter_str:
        url += "?$filter=" + urllib.parse.quote(filter_str)
    data = fetch_json(url, cache_name or f"{code}.json")
    return data.get("value", [])


def ru_name(code: str, en_names: dict[str, str]) -> str:
    return RU_NAMES.get(code) or en_names.get(code, code)


def fmt_ru(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


# ---------------------------------------------------------------------------
# Подготовка данных
# ---------------------------------------------------------------------------

print("Скачиваю данные WHO GHO ...")
country_dims = fetch_json(f"{API}/DIMENSION/COUNTRY/DimensionValues", "country_dimensions.json")["value"]
EN_NAMES = {d["Code"]: d["Title"] for d in country_dims}

# 1818: прогнозы 2021-2030, опубликованы 21.06.2024 (в API есть и старые строки 2018 г. — отбрасываем)
proj_rows_all = gho(
    "SA_0000001818",
    "Dim1 eq 'SEX_BTSX' and TimeDim ge 2021",
    "SA_0000001818_2021plus.json",
)
proj_rows = [
    r for r in proj_rows_all
    if r.get("SpatialDimType") == "COUNTRY"
    and r.get("Dim1") == "SEX_BTSX"
    and str(r.get("Date", "")).startswith("2024-06-21")
]
MEMBERS = sorted({r["SpatialDim"] for r in proj_rows if r["TimeDim"] == 2024})
print(f"  WHO Member States в прогнозном наборе 1818 (2024): {len(MEMBERS)}")

# 1688: общее потребление, факт 2010-2023 (2024 повторяет 2023 — не используем)
act1688_rows = gho(
    "SA_0000001688",
    "Dim1 eq 'SEX_BTSX' and TimeDim ge 2010",
    "SA_0000001688_2010plus.json",
)
act_total: dict[tuple[str, int], float] = {}
for r in act1688_rows:
    if r.get("SpatialDimType") != "COUNTRY" or r.get("Dim1") != "SEX_BTSX":
        continue
    if r["SpatialDim"] not in MEMBERS:
        continue
    key = (r["SpatialDim"], int(r["TimeDim"]))
    assert key not in act_total, f"duplicate {key}"
    act_total[key] = float(r["NumericValue"])

# 1400: записанное потребление, ежегодно 2010-2024, только итог по всем видам напитков
rec1400_rows = gho(
    "SA_0000001400",
    "Dim1 eq 'ALCOHOLTYPE_SA_TOTAL' and TimeDim ge 2010",
    "SA_0000001400_total_2010plus.json",
)
recorded: dict[tuple[str, int], float] = {}
for r in rec1400_rows:
    if r.get("SpatialDimType") != "COUNTRY" or r.get("Dim1") != "ALCOHOLTYPE_SA_TOTAL":
        continue
    if r["SpatialDim"] not in MEMBERS:
        continue
    key = (r["SpatialDim"], int(r["TimeDim"]))
    assert key not in recorded, f"duplicate {key}"
    recorded[key] = float(r["NumericValue"])

projections: dict[tuple[str, int], float] = {}
for r in proj_rows:
    if r["SpatialDim"] in MEMBERS:
        projections[(r["SpatialDim"], int(r["TimeDim"]))] = float(r["NumericValue"])

# Проверка: 2024 в 1688 совпадает с 2023 у всех стран
same_2324 = sum(
    1 for c in MEMBERS
    if (c, 2024) in act_total and (c, 2023) in act_total and act_total[(c, 2024)] == act_total[(c, 2023)]
)
n_both = sum(1 for c in MEMBERS if (c, 2024) in act_total and (c, 2023) in act_total)
print(f"  1688: стран с данными за 2024 = {sum((c, 2024) in act_total for c in MEMBERS)}; "
      f"значение 2024 совпадает с 2023 у {same_2324} из {n_both}")

ACT_YEARS_C1 = list(range(2010, 2024))  # 2010..2023
PROJ_YEARS_C1 = [2024, 2025, 2026]
ALL_YEARS_C1 = list(range(2010, 2027))

# --- График 1: топ-10 по последнему фактическому году (2023) + Россия ---
vals_1688_2023 = {c: act_total[(c, 2023)] for c in MEMBERS if (c, 2023) in act_total}
ranked_1688_2023 = sorted(vals_1688_2023.items(), key=lambda kv: (-kv[1], kv[0]))
top10_c1 = [c for c, _ in ranked_1688_2023[:10]]
assert "RUS" not in top10_c1
countries_c1 = top10_c1 + ["RUS"]
rank_rus_1688_2023 = [c for c, _ in ranked_1688_2023].index("RUS") + 1
val_rus_1688_2023 = act_total[("RUS", 2023)]

vals_1818_2026 = {c: projections[(c, 2026)] for c in MEMBERS if (c, 2026) in projections}
ranked_1818_2026 = sorted(vals_1818_2026.items(), key=lambda kv: (-kv[1], kv[0]))
rank_rus_1818_2026 = [c for c, _ in ranked_1818_2026].index("RUS") + 1
val_rus_1818_2026 = projections[("RUS", 2026)]

# полнота рядов для выбранных стран
for c in countries_c1:
    for y in ACT_YEARS_C1:
        assert (c, y) in act_total, f"1688: нет данных {c} {y}"
    for y in PROJ_YEARS_C1:
        assert (c, y) in projections, f"1818: нет данных {c} {y}"

# --- График 2: топ-10 по 2024 (записанное потребление) + Россия ---
REC_YEARS_C2 = list(range(2010, 2025))  # 2010..2024
ALL_YEARS_C2 = list(range(2010, 2027))
vals_1400_2024 = {c: recorded[(c, 2024)] for c in MEMBERS if (c, 2024) in recorded}
ranked_1400_2024 = sorted(vals_1400_2024.items(), key=lambda kv: (-kv[1], kv[0]))
top10_c2 = [c for c, _ in ranked_1400_2024[:10]]
assert "RUS" not in top10_c2
countries_c2 = top10_c2 + ["RUS"]
rank_rus_1400_2024 = [c for c, _ in ranked_1400_2024].index("RUS") + 1
val_rus_1400_2024 = recorded[("RUS", 2024)]
for c in countries_c2:
    for y in REC_YEARS_C2:
        assert (c, y) in recorded, f"1400: нет данных {c} {y}"

print("Топ-10 графика 1 (1688, 2023):", [(c, round(act_total[(c, 2023)], 2)) for c in top10_c1])
print("  Россия 2023:", round(val_rus_1688_2023, 2), "место", rank_rus_1688_2023,
      "| прогноз 2026:", round(val_rus_1818_2026, 2), "место", rank_rus_1818_2026)
print("Топ-10 графика 2 (1400, 2024):", [(c, round(recorded[(c, 2024)], 2)) for c in top10_c2])
print("  Россия 2024:", round(val_rus_1400_2024, 2), "место", rank_rus_1400_2024)

# ---------------------------------------------------------------------------
# Выгрузка CSV
# ---------------------------------------------------------------------------

long_rows = []
for c in countries_c1:
    for y in ACT_YEARS_C1:
        long_rows.append({
            "chart": "1_voz_total",
            "indicator": SOURCES["1688"]["code"],
            "source_url": SOURCES["1688"]["url"],
            "country_code": c,
            "country_ru": ru_name(c, EN_NAMES),
            "country_en": EN_NAMES.get(c, c),
            "year": y,
            "value_litres_pure_alcohol": round(act_total[(c, y)], 4),
            "data_type": "actual",
        })
    for y in PROJ_YEARS_C1:
        long_rows.append({
            "chart": "1_voz_total",
            "indicator": SOURCES["1818"]["code"],
            "source_url": SOURCES["1818"]["url"],
            "country_code": c,
            "country_ru": ru_name(c, EN_NAMES),
            "country_en": EN_NAMES.get(c, c),
            "year": y,
            "value_litres_pure_alcohol": round(projections[(c, y)], 4),
            "data_type": "projection",
        })
    # 2024 в 1688 — дубль 2023, не включаем
for c in countries_c2:
    for y in REC_YEARS_C2:
        long_rows.append({
            "chart": "2_who_gho_recorded",
            "indicator": SOURCES["1400"]["code"],
            "source_url": SOURCES["1400"]["url"],
            "country_code": c,
            "country_ru": ru_name(c, EN_NAMES),
            "country_en": EN_NAMES.get(c, c),
            "year": y,
            "value_litres_pure_alcohol": round(recorded[(c, y)], 4),
            "data_type": "actual",
        })

df_long = pd.DataFrame(long_rows)
df_long.to_csv(BASE / "data_selected_countries_long.csv", index=False, encoding="utf-8-sig")

# Широкие таблицы для удобной проверки
def wide_table(countries, years, getter):
    rows = []
    for c in countries:
        row = {"country_code": c, "country_ru": ru_name(c, EN_NAMES), "country_en": EN_NAMES.get(c, c)}
        for y in years:
            v = getter(c, y)
            row[str(y)] = None if v is None else round(v, 3)
        rows.append(row)
    return pd.DataFrame(rows)

wide1 = wide_table(
    countries_c1, ALL_YEARS_C1,
    lambda c, y: act_total.get((c, y)) if y <= 2023 else projections.get((c, y)),
)
wide1.to_csv(BASE / "chart_1_voz_total_data.csv", index=False, encoding="utf-8-sig")

wide2 = wide_table(
    countries_c2, ALL_YEARS_C2,
    lambda c, y: recorded.get((c, y)) if y <= 2024 else None,
)
wide2.to_csv(BASE / "chart_2_who_gho_recorded_data.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------------------
# Matplotlib: общие настройки
# ---------------------------------------------------------------------------

def pick_font() -> str:
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Segoe UI", "DejaVu Sans", "Arial", "Liberation Sans"]:
        if name in available:
            return name
    return "DejaVu Sans"


FONT = pick_font()
plt.rcParams.update({
    "font.family": FONT,
    "font.size": 10,
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

TAB10 = ["#1f77b4", "#e07a00", "#2e9e44", "#c0392b", "#8e5fb5",
         "#8c564b", "#d64f9e", "#6b6b6b", "#9c8a00", "#0f9bb0"]
RUSSIA_COLOR = "#111111"


def spread_labels(values: list[float], ymin: float, ymax: float, gap: float) -> list[float]:
    """Раздвигает подписи по вертикали, сохраняя порядок (values can be in any order)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    pos = [0.0] * len(values)
    last = ymin
    for i in order:
        y = max(values[i], last)
        pos[i] = y
        last = y + gap
    overflow = pos[order[-1]] - ymax
    if overflow > 0:
        for i in order:
            pos[i] -= overflow
        # если снизу вылезли — поднимаем
        under = ymin - min(pos)
        if under > 0:
            for i in order:
                pos[i] += under
    return pos


def draw_chart(
    out_path: Path,
    *,
    countries: list[str],
    series: dict[str, dict[int, float]],          # значения для линии (факт + прогноз, если есть)
    actual_end: int,
    projection_years: list[int] | None,
    x_axis_years: list[int],
    ylim: tuple[float, float],
    title: str,
    subtitle_lines: list[str],
    footnote_lines: list[str],
    region_span: tuple[float, float],
    region_color: str,
    region_text: str,
    region_text_xy: tuple[float, float],
    region_text_rotation: float = 0,
    region_text_ha: str = "center",
    label_x: float,
    label_dx_line: float,
    label_gap_litres: float,
    xlim: tuple[float, float],
    output_size: tuple[float, float] = (16.4, 9.4),
):
    fig, ax = plt.subplots(figsize=output_size)
    fig.subplots_adjust(left=0.062, right=0.79, top=0.835, bottom=0.16)

    # фон зоны прогноза / отсутствия данных
    ax.axvspan(region_span[0], region_span[1], color=region_color, zorder=0, lw=0)
    ax.axvline(region_span[0], color="#b0b0b0", lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.text(region_text_xy[0], region_text_xy[1], region_text, fontsize=10.5, color="#666666",
            ha=region_text_ha, va="center", rotation=region_text_rotation, zorder=2, linespacing=1.35)

    endpoint_values: list[float] = []
    end_x = projection_years[-1] if projection_years else actual_end
    for idx, c in enumerate(countries):
        is_rus = c == "RUS"
        color = RUSSIA_COLOR if is_rus else TAB10[idx % len(TAB10)]
        lw = 3.2 if is_rus else 1.9
        ms = 4.8 if is_rus else 3.4
        z = 7 if is_rus else 4
        ys = series[c]

        actual_x = [y for y in range(2010, actual_end + 1) if y in ys]
        actual_y = [ys[y] for y in actual_x]
        (line,) = ax.plot(actual_x, actual_y, color=color, lw=lw, marker="o", ms=ms,
                          mfc=color, mec="white", mew=0.7, zorder=z, solid_capstyle="round")
        if is_rus:
            line.set_path_effects([pe.Stroke(linewidth=lw + 2.2, foreground="white"), pe.Normal()])

        if projection_years:
            px = [y for y in projection_years if y in ys]
            py = [ys[y] for y in px]
            (pl,) = ax.plot(px, py, color=color, lw=lw * 0.92, ls=(0, (3.6, 2.4)),
                            marker="o", ms=ms, mfc="white", mec=color, mew=1.3,
                            zorder=z)
            if is_rus:
                pl.set_path_effects([pe.Stroke(linewidth=lw + 2.2, foreground="white"), pe.Normal()])
        endpoint_values.append(ys[end_x])

    # подписи справа с разведением по вертикали
    adj = spread_labels(endpoint_values, ylim[0] + 0.6, ylim[1] - 0.7, label_gap_litres)
    for idx, c in enumerate(countries):
        is_rus = c == "RUS"
        color = RUSSIA_COLOR if is_rus else TAB10[idx % len(TAB10)]
        y_end = endpoint_values[idx]
        ax.annotate(
            "",
            xy=(end_x, y_end),
            xytext=(label_x - 0.07, adj[idx]),
            arrowprops=dict(arrowstyle="-", color="#9a9a9a" if not is_rus else "#444444",
                            lw=1.0 if not is_rus else 1.6, alpha=0.75,
                            shrinkA=0, shrinkB=3),
            annotation_clip=False,
        )
        ax.text(
            label_x, adj[idx],
            f"{ru_name(c, EN_NAMES)} — {fmt_ru(y_end)}",
            fontsize=11.2 if is_rus else 10.2,
            fontweight="bold" if is_rus else "normal",
            color=color, va="center", ha="left", clip_on=False, zorder=10,
        )

    # оси
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks(x_axis_years)
    ax.set_xticklabels([str(y) for y in x_axis_years], fontsize=9.6)
    ax.tick_params(axis="y", labelsize=9.6, colors="#333333")
    ax.tick_params(axis="x", colors="#333333")
    ax.set_ylabel("л чистого спирта на человека 15+ в год", fontsize=11, color="#222222", labelpad=10)
    ax.grid(axis="y", color="#d9d9d9", lw=0.8, ls="-", alpha=0.9, zorder=0)
    ax.grid(axis="x", color="#eeeeee", lw=0.8, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(axis="both", length=0)

    # заголовок и подзаголовок
    fig.text(0.062, 0.962, title, fontsize=20.5, fontweight="bold", color="#111111", ha="left", va="top")
    y0 = 0.918
    for i, line in enumerate(subtitle_lines):
        fig.text(0.062, y0 - i * 0.029, line, fontsize=11.0, color="#3d3d3d", ha="left", va="top")

    # сноски
    for i, line in enumerate(footnote_lines):
        fig.text(0.062, 0.077 - i * 0.0185, line, fontsize=7.35, color="#555555", ha="left", va="top")

    fig.savefig(out_path, dpi=170, facecolor="white")
    plt.close(fig)
    print("  сохранено:", out_path)


# ---------------------------------------------------------------------------
# График 1: ВОЗ, общее потребление (2010-2023 факт + прогноз 2024-2026)
# ---------------------------------------------------------------------------

series_c1: dict[str, dict[int, float]] = {}
for c in countries_c1:
    d = {y: act_total[(c, y)] for y in ACT_YEARS_C1}
    d.update({y: projections[(c, y)] for y in PROJ_YEARS_C1})
    series_c1[c] = d

draw_chart(
    BASE / "chart_1_voz_total_2010-2026.png",
    countries=countries_c1,
    series=series_c1,
    actual_end=2023,
    projection_years=PROJ_YEARS_C1,
    x_axis_years=ALL_YEARS_C1,
    ylim=(0, 20),
    title="ВОЗ: общее потребление алкоголя на душу населения (15+), 2010–2026",
    subtitle_lines=[
        "Литры чистого спирта на человека 15+ в год · записанный + незаписанный алкоголь · 3-летнее среднее (SDG 3.5.2, WHO GHO SA_0000001688)",
        "Топ-10 стран по факту 2023 г. + Россия. Сплошная — факт 2010–2023, пунктир — прогноз ВОЗ 2024–2026 (SA_0000001818, ревизия 2024 г.; не соединён с фактом)",
        f"Россия: {rank_rus_1688_2023}-е место в 2023 г. ({fmt_ru(val_rus_1688_2023, 2)} л); прогноз на 2026 г. — {rank_rus_1818_2026}-е место ({fmt_ru(val_rus_1818_2026, 2)} л). Подписи справа — значения 2026 г. (прогноз).",
    ],
    footnote_lines=[
        "Источник (WHO Global Health Observatory, GHO API): факт — SA_0000001688 · https://ghoapi.azureedge.net/api/SA_0000001688   |   прогноз — SA_0000001818 · https://ghoapi.azureedge.net/api/SA_0000001818",
        "Определения и данные ВОЗ: https://www.who.int/data/gho/data/themes/global-information-system-on-alcohol-and-health   ·   Доклад ВОЗ «Global status report on alcohol and health 2024»: https://www.who.int/publications/i/item/9789240096745",
        "Данные GHO обновлены 15.06.2026 (факт) и 21.06.2024 (прогноз). 187 государств — членов ВОЗ из набора SA_0000001818, без зависимых территорий.",
        "Примечание: прогноз SA_0000001818 (2021–2030) основан на ревизии 2024 г. и расходится с обновлёнными оценками 2021–2023 гг., поэтому пунктир 2024–2026 не соединён с фактом; значение 2024 г. в SA_0000001688 повторяет 2023 г. и не используется.",
    ],
    region_span=(2023.5, 2026.5),
    region_color="#fff1df",
    region_text="прогноз ВОЗ\n(SA_0000001818)",
    region_text_xy=(2025.05, 19.25),
    region_text_rotation=0,
    label_x=2026.68,
    label_dx_line=0.1,
    label_gap_litres=0.78,
    xlim=(2009.55, 2026.5),
)

# ---------------------------------------------------------------------------
# График 2: WHO GHO, записанное потребление (2010-2024 факт; 2025-2026 нет данных)
# ---------------------------------------------------------------------------

series_c2: dict[str, dict[int, float]] = {}
for c in countries_c2:
    series_c2[c] = {y: recorded[(c, y)] for y in REC_YEARS_C2}

draw_chart(
    BASE / "chart_2_who_gho_recorded_2010-2026.png",
    countries=countries_c2,
    series=series_c2,
    actual_end=2024,
    projection_years=None,
    x_axis_years=ALL_YEARS_C2,
    ylim=(0, 18),
    title="WHO GHO: записанное потребление алкоголя на душу населения (15+), 2010–2026",
    subtitle_lines=[
        "Литры чистого спирта на человека 15+ в год · только записанный (учтённый) алкоголь · ежегодные данные без сглаживания (WHO GHO SA_0000001400)",
        "Топ-10 стран по последнему году с данными (2024) + Россия для сравнения. Официальные данные GHO опубликованы по 2024 г. включительно",
        f"Россия: {rank_rus_1400_2024}-е место в 2024 г. ({fmt_ru(val_rus_1400_2024, 2)} л). За 2025–2026 гг. официальной статистики GHO ещё нет — линии не продлены.",
    ],
    footnote_lines=[
        "Источник (WHO Global Health Observatory, GHO API): SA_0000001400, Dim1 = ALCOHOLTYPE_SA_TOTAL · https://ghoapi.azureedge.net/api/SA_0000001400",
        "Определения и данные ВОЗ: https://www.who.int/data/gho/data/themes/global-information-system-on-alcohol-and-health   ·   Доклад ВОЗ «Global status report on alcohol and health 2024»: https://www.who.int/publications/i/item/9789240096745",
        "Данные GHO обновлены 06.07.2026. 187 государств — членов ВОЗ из набора SA_0000001818, без зависимых территорий. Подписи справа — значения 2024 г. (последние опубликованные).",
    ],
    region_span=(2024.5, 2026.5),
    region_color="#f1f1f1",
    region_text="2025–2026:\nофициальных данных GHO\nещё нет",
    region_text_xy=(2025.5, 1.35),
    region_text_rotation=0,
    label_x=2024.22,
    label_dx_line=0.1,
    label_gap_litres=0.66,
    xlim=(2009.55, 2026.5),
)

# ---------------------------------------------------------------------------
# Интерактивный HTML (Plotly, offline)
# ---------------------------------------------------------------------------

import plotly.graph_objects as go
from plotly.offline import get_plotlyjs


def build_plotly_figure(
    countries: list[str],
    series: dict[str, dict[int, float]],
    actual_end: int,
    projection_years: list[int] | None,
    years: list[int],
    ylim: tuple[float, float],
    region_span: tuple[float, float],
    region_color: str,
    region_text: str,
    region_text_xy: tuple[float, float],
    y_title: str,
):
    fig = go.Figure()
    end_x = projection_years[-1] if projection_years else actual_end
    for idx, c in enumerate(countries):
        is_rus = c == "RUS"
        color = RUSSIA_COLOR if is_rus else TAB10[idx % len(TAB10)]
        width = 4.2 if is_rus else 2.2
        name = ru_name(c, EN_NAMES)
        ys = series[c]
        actual_x = [y for y in range(2010, actual_end + 1) if y in ys]
        actual_y = [ys[y] for y in actual_x]
        custom = [[name, y, ys[y], "факт"] for y in actual_x]
        fig.add_trace(go.Scatter(
            x=actual_x, y=actual_y, mode="lines+markers", name=name,
            line=dict(color=color, width=width),
            marker=dict(size=6.5 if is_rus else 4.5),
            customdata=custom,
            hovertemplate="<b>%{customdata[0]}</b><br>Год: %{customdata[1]}<br>Значение: %{customdata[2]:.2f} л<br>%{customdata[3]}<extra></extra>",
            legendgroup=name, showlegend=True,
        ))
        if projection_years:
            px = [y for y in projection_years if y in ys]
            py = [ys[y] for y in px]
            custom_p = [[name, y, ys[y], "прогноз ВОЗ"] for y in px]
            fig.add_trace(go.Scatter(
                x=px, y=py, mode="lines+markers", name=name + " (прогноз)",
                line=dict(color=color, width=width, dash="dash"),
                marker=dict(size=5.5 if is_rus else 4.5, color="white", line=dict(color=color, width=1.6)),
                customdata=custom_p,
                hovertemplate="<b>%{customdata[0]}</b><br>Год: %{customdata[1]}<br>Значение: %{customdata[2]:.2f} л<br>%{customdata[3]}<extra></extra>",
                legendgroup=name, showlegend=False,
            ))
    fig.add_vrect(x0=region_span[0], x1=region_span[1], fillcolor=region_color, opacity=0.9, line_width=0, layer="below")
    fig.add_vline(x=region_span[0], line_width=1, line_dash="dash", line_color="#999999")
    fig.add_annotation(
        x=region_text_xy[0], y=region_text_xy[1], text=region_text.replace("\n", "<br>"),
        showarrow=False, font=dict(size=12, color="#666666"), align="center",
    )
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Segoe UI, Arial, sans-serif", size=12.5, color="#222222"),
        height=620,
        margin=dict(l=70, r=30, t=20, b=55),
        hovermode="closest",
        xaxis=dict(title=None, dtick=1, tick0=2010, range=[2009.5, 2026.6], fixedrange=False,
                   showgrid=True, gridcolor="#eeeeee", zeroline=False),
        yaxis=dict(title=y_title, range=[ylim[0], ylim[1]], gridcolor="#dcdcdc", zeroline=False),
        legend=dict(orientation="h", yanchor="top", y=-0.14, xanchor="left", x=0, font=dict(size=11.5),
                    tracegroupgap=6),
        plot_bgcolor="white", paper_bgcolor="white",
    )
    return fig


fig1_html = build_plotly_figure(
    countries=countries_c1,
    series=series_c1,
    actual_end=2023,
    projection_years=PROJ_YEARS_C1,
    years=ALL_YEARS_C1,
    ylim=(0, 20),
    region_span=(2023.5, 2026.5),
    region_color="#fff1df",
    region_text="прогноз ВОЗ (SA_0000001818)",
    region_text_xy=(2025.05, 19.1),
    y_title="л чистого спирта на человека 15+ в год",
)
fig2_html = build_plotly_figure(
    countries=countries_c2,
    series=series_c2,
    actual_end=2024,
    projection_years=None,
    years=ALL_YEARS_C2,
    ylim=(0, 18),
    region_span=(2024.5, 2026.5),
    region_color="#f1f1f1",
    region_text="2025–2026:\nофициальных\nданных GHO нет",
    region_text_xy=(2025.45, 1.2),
    y_title="л чистого спирта на человека 15+ в год",
)

def html_table(countries, year, getter):
    rows = []
    for i, c in enumerate(countries):
        if c == "RUS":
            continue
        rows.append(
            f"<tr><td>{i + 1}</td><td>{ru_name(c, EN_NAMES)}</td><td><code>{c}</code></td>"
            f"<td class='num'>{fmt_ru(getter(c, year), 2)}</td></tr>"
        )
    return "\n".join(rows)


html = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Потребление алкоголя на душу населения: ВОЗ и WHO GHO, 2010–2026</title>
<style>
  body {{ font-family: "Segoe UI", Arial, sans-serif; margin: 0; background: #f7f7f5; color: #1c1c1c; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 28px 22px 60px; }}
  h1 {{ font-size: 27px; margin: 0 0 8px; line-height: 1.25; }}
  .lead {{ color: #444; font-size: 15px; line-height: 1.55; margin: 0 0 26px; }}
  .card {{ background: #fff; border: 1px solid #e3e3df; border-radius: 12px; padding: 22px 24px 18px; margin-bottom: 26px; }}
  .card h2 {{ font-size: 19.5px; margin: 0 0 6px; line-height: 1.3; }}
  .card .sub {{ color: #4a4a4a; font-size: 13.5px; line-height: 1.5; margin: 0 0 12px; }}
  .card .note {{ background: #faf8f2; border-left: 3px solid #d9b26f; padding: 9px 12px; font-size: 13px; color: #4a4a4a; line-height: 1.45; margin: 12px 0 0; }}
  .src {{ font-size: 12.5px; color: #555; line-height: 1.55; margin-top: 12px; word-break: break-word; }}
  .src a {{ color: #1b5e9e; }}
  table {{ border-collapse: collapse; width: 100%; margin: 10px 0 0; font-size: 13.5px; }}
  th, td {{ border-bottom: 1px solid #e7e7e3; padding: 6px 8px; text-align: left; }}
  th {{ background: #f4f4f1; font-weight: 600; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 22px; }}
  @media (max-width: 760px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  code {{ background: #f0f0ec; padding: 1px 5px; border-radius: 4px; font-size: 12px; }}
  ul {{ line-height: 1.55; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Потребление алкоголя на душу населения (15+): 2010–2026</h1>
  <p class="lead">Два графика по официальным данным ВОЗ из WHO Global Health Observatory (GHO API):
  общее потребление (записанный + незаписанный алкоголь, SDG 3.5.2, с официальным прогнозом ВОЗ)
  и ежегодное записанное потребление. На каждом — 10 самых пьющих стран и Россия для сравнения.
  Страны — 187 государств — членов ВОЗ, представленных в наборе прогноза ВОЗ (без зависимых территорий). Наведите курсор на линию, чтобы увидеть точное значение.</p>

  <div class="card">
    <h2>1. ВОЗ: общее потребление алкоголя (записанный + незаписанный), 2010–2026</h2>
    <p class="sub">Литры чистого спирта на человека 15+ в год · 3-летнее среднее (SDG 3.5.2, <code>SA_0000001688</code>) ·
    факт 2010–2023, сплошные линии; прогноз ВОЗ 2024–2026 (<code>SA_0000001818</code>, ревизия 2024 г.), пунктир.
    Топ-10 — по фактическому 2023 году. Россия: {rank_rus_1688_2023}-е место в 2023 г. ({fmt_ru(val_rus_1688_2023, 2)} л),
    прогноз на 2026 г. — {rank_rus_1818_2026}-е место ({fmt_ru(val_rus_1818_2026, 2)} л).</p>
    {fig1_html.to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False, "responsive": True})}
    <div class="note">Две официальные серии ВОЗ основаны на разных ревизиях данных: фактические оценки <code>SA_0000001688</code> обновлены 15.06.2026,
    а прогноз <code>SA_0000001818</code> опубликован 21.06.2024 и на 2021–2023 гг. расходится с обновлённым фактом. Поэтому пунктир прогноза 2024–2026
    не соединён с фактической линией 2023 г. и нарисован отдельно. Значение 2024 г. в <code>SA_0000001688</code> совпадает с 2023 г. у всех стран
    (повтор последнего значения) и как факт не используется.</div>
    <div class="src"><b>Источники:</b>
      <a href="{LINKS['api_1688']}">{LINKS['api_1688']}</a> (факт, обновлён 15.06.2026) ·
      <a href="{LINKS['api_1818']}">{LINKS['api_1818']}</a> (прогноз, 21.06.2024) ·
      <a href="{LINKS['gho_theme']}">WHO GHO: Global Information System on Alcohol and Health</a> ·
      <a href="{LINKS['who_report_2024']}">WHO Global status report on alcohol and health 2024</a>
    </div>
  </div>

  <div class="card">
    <h2>2. WHO GHO: записанное потребление алкоголя (ежегодно), 2010–2024</h2>
    <p class="sub">Литры чистого спирта на человека 15+ в год · только записанный (учтённый) алкоголь ·
    ежегодные данные без сглаживания (<code>SA_0000001400</code>, <code>Dim1 = ALCOHOLTYPE_SA_TOTAL</code>).
    Топ-10 — по последнему году с данными (2024). Россия: {rank_rus_1400_2024}-е место в 2024 г. ({fmt_ru(val_rus_1400_2024, 2)} л).
    За 2025–2026 гг. официальных данных GHO нет — линии не продлены.</p>
    {fig2_html.to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False, "responsive": True})}
    <div class="note">Показатель учитывает только записанный алкоголь и не включает домашний/нелегальный;
    поэтому значения и места России здесь ниже, чем в общем потреблении (график 1). API обновлён 06.07.2026, последний год — 2024.</div>
    <div class="src"><b>Источники:</b>
      <a href="{LINKS['api_1400']}">{LINKS['api_1400']}</a> ·
      <a href="{LINKS['gho_theme']}">WHO GHO: Global Information System on Alcohol and Health</a> ·
      <a href="{LINKS['who_report_2024']}">WHO Global status report on alcohol and health 2024</a>
    </div>
  </div>

  <div class="card">
    <h2>Топ-10 стран на последний фактический год</h2>
    <div class="grid">
      <div>
        <h3 style="font-size:15px;margin:6px 0 2px;">График 1 · общее потребление, 2023 (SA_0000001688)</h3>
        <table>
          <thead><tr><th>#</th><th>Страна</th><th>Код</th><th class="num">л/чел. 15+</th></tr></thead>
          <tbody>
            {html_table(top10_c1, 2023, lambda c, y: act_total[(c, y)])}
            <tr style="font-weight:600;background:#f7f7f4"><td>{rank_rus_1688_2023}</td><td>Россия (для сравнения)</td><td><code>RUS</code></td><td class="num">{fmt_ru(val_rus_1688_2023, 2)}</td></tr>
          </tbody>
        </table>
      </div>
      <div>
        <h3 style="font-size:15px;margin:6px 0 2px;">График 2 · записанное потребление, 2024 (SA_0000001400)</h3>
        <table>
          <thead><tr><th>#</th><th>Страна</th><th>Код</th><th class="num">л/чел. 15+</th></tr></thead>
          <tbody>
            {html_table(top10_c2, 2024, lambda c, y: recorded[(c, y)])}
            <tr style="font-weight:600;background:#f7f7f4"><td>{rank_rus_1400_2024}</td><td>Россия (для сравнения)</td><td><code>RUS</code></td><td class="num">{fmt_ru(val_rus_1400_2024, 2)}</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>

  <div class="card">
    <h2>Как проверить и что важно учитывать</h2>
    <ul>
      <li><b>График 1 (ВОЗ, общее потребление).</b> Показатель SDG 3.5.2 «Alcohol, total per capita (15+) consumption, three-year average» — оценка общего (записанного и незаписанного) потребления в литрах чистого спирта на человека 15+ в год, трёхлетнее среднее. API: <a href="{LINKS['api_1688']}">{LINKS['api_1688']}</a>. Прогноз: <a href="{LINKS['api_1818']}">{LINKS['api_1818']}</a> (опубликован 21.06.2024, горизонт до 2030 г.).</li>
      <li><b>График 2 (WHO GHO, записанное потребление).</b> Показатель «Alcohol, recorded per capita (15+) consumption, by beverage type» (итог по всем видам напитков) — ежегодные значения без сглаживания, только записанный алкоголь. API: <a href="{LINKS['api_1400']}">{LINKS['api_1400']}</a>. Последний год в API — 2024; за 2025–2026 данных нет.</li>
      <li><b>Почему ряды различаются.</b> В общем потреблении (график 1) учитывается незаписанный алкоголь (домашнее производство, нелегальный оборот и т. п.), а значения сглажены трёхлетним средним; в записанном (график 2) — только учтённый алкоголь. Поэтому состав топ-10 и позиция России отличаются.</li>
      <li><b>Годы 2010–2026.</b> Для общего потребления фактические оценки есть по 2023 г., официальный прогноз ВОЗ — на 2024–2026 гг. (и дальше до 2030 г.). Прогноз <code>SA_0000001818</code> опубликован в 2024 г. и основан на предыдущей ревизии данных, поэтому его значения за 2021–2023 гг. не совпадают с обновлёнными фактическими оценками <code>SA_0000001688</code>; на графике пунктир 2024–2026 не соединён с фактической линией 2023 г. Для записанного потребления фактические данные есть по 2024 г.; на 2025–2026 гг. официальных значений нет, поэтому линии заканчиваются 2024 годом.</li>
      <li><b>Отбор стран.</b> На каждом графике — топ-10 по последнему фактическому году соответствующего показателя (2023 для общего потребления, 2024 для записанного) плюс Россия. Топ-10 не пересчитывается для каждого года, иначе на одном графике было бы слишком много линий. Используются 187 государств — членов ВОЗ; зависимые территории (Виргинские острова, Тёркс и Кайкос, Кюрасао и др.), которые есть в <code>SA_0000001688</code>, исключены, чтобы не искажать список «стран».</li>
      <li><b>Воспроизводимость.</b> Все значения выгружены в <code>chart_1_voz_total_data.csv</code>, <code>chart_2_who_gho_recorded_data.csv</code> и <code>data_selected_countries_long.csv</code>; скрипт <code>build_charts.py</code> заново скачивает данные из GHO API и перестраивает графики.</li>
    </ul>
  </div>
</div>
<script>{get_plotlyjs()}</script>
</body>
</html>
"""
# Plotly скрипт должен идти до графиков; вставляем его в <head>
html = html.replace("<script>" + get_plotlyjs() + "</script>\n</body>", "</body>")
html = html.replace("<head>", "<head>\n<script>" + get_plotlyjs() + "</script>", 1)
(BASE / "alcohol_charts.html").write_text(html, encoding="utf-8")
print("  сохранено:", BASE / "alcohol_charts.html")

# ---------------------------------------------------------------------------
# README.md
# ---------------------------------------------------------------------------

def md_table(countries, year, getter, rank_override=None, extra_rus=True):
    lines = ["| # | Страна | Код | л чистого спирта на чел. 15+ |", "|---:|---|---|---:|"]
    for i, c in enumerate(countries, start=1):
        lines.append(f"| {i} | {ru_name(c, EN_NAMES)} | `{c}` | {fmt_ru(getter(c, year), 2)} |")
    if extra_rus and "RUS" not in countries:
        lines.append(f"| {rank_override} | Россия (для сравнения) | `RUS` | {fmt_ru(getter('RUS', year), 2)} |")
    return "\n".join(lines)


readme = f"""# Потребление алкоголя на душу населения (15+), 2010–2026

Два графика по официальным данным ВОЗ (WHO Global Health Observatory, GHO API):

- `chart_1_voz_total_2010-2026.png` — **ВОЗ: общее потребление алкоголя** (записанный + незаписанный), 3-летнее среднее, SDG 3.5.2: факт 2010–2023 + официальный прогноз ВОЗ 2024–2026.
- `chart_2_who_gho_recorded_2010-2026.png` — **WHO GHO: записанное потребление алкоголя** (только учтённый алкоголь), ежегодные данные 2010–2024; за 2025–2026 официальных данных нет.
- `alcohol_charts.html` — интерактивная версия обоих графиков (открывается в браузере, работает офлайн).
- `chart_1_voz_total_data.csv`, `chart_2_who_gho_recorded_data.csv` — таблицы значений по выбранным странам, 2010–2026.
- `data_selected_countries_long.csv` — те же данные в длинном формате с указанием индикатора, ссылки и типа данных (`actual` / `projection`).
- `data/raw/` — исходные ответы GHO API, сохранённые при построении.
- `build_charts.py` — скрипт, который заново скачивает данные и строит графики и HTML.

## Официальные источники и ссылки

| Что | Индикатор WHO GHO | Ссылка |
|---|---|---|
| График 1, факт 2010–2023 | `SA_0000001688` — Alcohol, total per capita (15+) consumption (SDG 3.5.2), three-year average | <{LINKS['api_1688']}> |
| График 1, прогноз 2024–2026 | `SA_0000001818` — Alcohol, total (recorded + unrecorded) per capita (15+) consumption, projections | <{LINKS['api_1818']}> |
| График 2, факт 2010–2024 | `SA_0000001400`, `Dim1 = ALCOHOLTYPE_SA_TOTAL` — Alcohol, recorded per capita (15+) consumption, by beverage type | <{LINKS['api_1400']}> |
| Тема WHO GHO | Global Information System on Alcohol and Health | <{LINKS['gho_theme']}> |
| Доклад ВОЗ | Global status report on alcohol and health 2024 | <{LINKS['who_report_2024']}> |

Проверка значений России напрямую через API:

- общее потребление: <{LINKS['rus_1688']}>
- записанное потребление: <{LINKS['rus_1400']}>
- прогноз: <{LINKS['rus_1818']}>

## График 1. ВОЗ: общее потребление (2010–2026)

**Что показано:** литры чистого спирта на человека 15+ в год; общее потребление (записанный + незаписанный алкоголь), трёхлетнее среднее (SDG 3.5.2). Сплошные линии — фактические оценки 2010–2023 гг. (`SA_0000001688`), пунктир — официальный прогноз ВОЗ на 2024–2026 гг. (`SA_0000001818`, опубликован 21.06.2024). Данные GHO обновлены 15.06.2026.

**Топ-10 стран по последнему фактическому году (2023) + Россия** (всего 187 государств — членов ВОЗ; значения в л):

{md_table(top10_c1, 2023, lambda c, y: act_total[(c, y)], rank_override=rank_rus_1688_2023)}

Россия в 2023 г.: **{rank_rus_1688_2023}-е место, {fmt_ru(val_rus_1688_2023, 2)} л**. По прогнозу ВОЗ на 2026 г.: **{rank_rus_1818_2026}-е место, {fmt_ru(val_rus_1818_2026, 2)} л** (из {len(vals_1818_2026)} стран с прогнозом на 2026 г.).

Важно: в `SA_0000001688` значение за 2024 г. совпадает со значением за 2023 г. у всех {n_both} стран (последнее доступное 3-летнее среднее повторено), поэтому 2024 г. не используется как факт; для 2024–2026 гг. взят прогноз `SA_0000001818`. Прогноз `SA_0000001818` содержит значения за 2021–2030 гг. и опубликован 21.06.2024, то есть основан на предыдущей ревизии данных: на 2021–2023 гг. он не совпадает с обновлёнными фактическими оценками `SA_0000001688`. Чтобы не создавать ложной непрерывности, пунктир прогноза на 2024–2026 гг. на графике не соединён с фактической линией 2023 г. и показан отдельно.

## График 2. WHO GHO: записанное потребление (2010–2026)

**Что показано:** литры чистого спирта на человека 15+ в год; только записанный (учтённый) алкоголь, ежегодные значения без сглаживания (`SA_0000001400`, итог по всем видам напитков — `ALCOHOLTYPE_SA_TOTAL`). Фактические данные опубликованы по 2024 г. включительно; за 2025–2026 гг. официальных значений GHO нет, поэтому линии заканчиваются 2024 г., а зона 2025–2026 на графике пустая. API обновлён 06.07.2026.

**Топ-10 стран по последнему году с данными (2024) + Россия** (значения в л):

{md_table(top10_c2, 2024, lambda c, y: recorded[(c, y)], rank_override=rank_rus_1400_2024)}

Россия в 2024 г.: **{rank_rus_1400_2024}-е место, {fmt_ru(val_rus_1400_2024, 2)} л**.

## Методика и ограничения

- **Топ-10** на каждом графике выбран по последнему фактическому году соответствующего показателя (2023 для общего потребления, 2024 для записанного) и зафиксирован для всех лет, чтобы на графике было 11 читаемых линий (10 стран + Россия). Топ-10 не пересчитывается для каждого года.
- **Страны:** используются 187 государств — членов ВОЗ, представленных в наборе `SA_0000001818` (2024). Зависимые территории, которые присутствуют в `SA_0000001688` (Виргинские острова, Тёркс и Кайкос, Кюрасао, Аруба, Каймановы острова и др.), исключены. Черногория и Сербия отсутствуют в наборе `SA_0000001818` и также исключены для сопоставимости обоих графиков.
- **Общее vs записанное:** общее потребление включает незаписанный алкоголь (домашнее производство, нелегальный оборот и т. п.) и сглаживается трёхлетним средним; записанное — только учтённый алкоголь без сглаживания. Поэтому списки лидеров и позиция России различаются.
- **2025–2026:** для общего потребления используется официальный прогноз ВОЗ; для записанного потребления официальных данных нет, и они не подменяются оценками или экстраполяцией.
- **Единицы:** литры чистого спирта на душу населения в возрасте 15 лет и старше в год.

## Воспроизведение

```powershell
python build_charts.py
```

Скрипт требует пакеты `matplotlib`, `pandas`, `plotly` и доступ в интернет к `ghoapi.azureedge.net`.
"""
(BASE / "README.md").write_text(readme, encoding="utf-8")
print("  сохранено:", BASE / "README.md")
print("Готово.")
