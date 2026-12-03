"""Draws the README's two charts as light and dark SVGs: uv run python -m docs.charts.make_charts"""
import csv
import datetime as dt
from html import escape
import json
import math
from pathlib import Path

from swarms.trading.loop.significance import sharpe_bar

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEARCH_DAYS = 2100  # window 1's search period, 2020-01-01 to 2025-09-30
SEAL = dt.date(2025, 10, 1)
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
THEMES = {
    "light": {"surface": "#fcfcfb", "primary": "#0b0b0b", "secondary": "#52514e", "muted": "#898781",
              "grid": "#e1e0d9", "axis": "#c3c2b7", "band": "#f0efec", "series": "#2a78d6"},
    "dark": {"surface": "#1a1a19", "primary": "#f0efec", "secondary": "#c3c2b7", "muted": "#898781",
             "grid": "#2c2c2a", "axis": "#383835", "band": "#242423", "series": "#3987e5"},
}
WIDTH, HEIGHT = 760, 360
LEFT, RIGHT, TOP, BOTTOM = 64, 160, 84, 56
PLOT_WIDTH, PLOT_HEIGHT = WIDTH - LEFT - RIGHT, HEIGHT - TOP - BOTTOM


def text(x, y, content, *, fill, size=12, anchor="start", weight=400, numbers=False):
    style = ' style="font-variant-numeric: tabular-nums"' if numbers else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}"{style}>{escape(content)}</text>')


def line(x1, y1, x2, y2, stroke):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="1"/>'


def marker(x, y, colors):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{colors["series"]}" stroke="{colors["surface"]}" stroke-width="2"/>'


def path(points, colors):
    steps = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(points))
    return (f'<path d="{steps}" fill="none" stroke="{colors["series"]}" stroke-width="2" '
            'stroke-linejoin="round" stroke-linecap="round"/>')


def document(colors, title, subtitle, description, parts):
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'font-family="{FONT}" role="img" aria-labelledby="title description">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="description">{escape(description)}</desc>',
        f'<rect width="{WIDTH}" height="{HEIGHT}" rx="8" fill="{colors["surface"]}"/>',
        text(24, 34, title, fill=colors["primary"], size=17, weight=600),
        text(24, 56, subtitle, fill=colors["secondary"], size=13),
        *parts, "</svg>", ""])


def spark_points():
    points, total = [(dt.date(2020, 1, 1), 0.0)], 0.0
    with open(HERE / "spark-monthly.csv") as rows:
        for row in csv.DictReader(rows):
            year, month = map(int, row["month"].split("-"))
            total += float(row["net_return"])
            points.append((dt.date(year + month // 12, month % 12 + 1, 1), total * 100))
    return points


def spark_chart(colors):
    points = spark_points()
    first, last = points[0][0], points[-1][0]
    top = math.ceil(max(value for _, value in points) / 25) * 25

    def x(day):
        return LEFT + (day - first).days / (last - first).days * PLOT_WIDTH

    def y(value):
        return TOP + (1 - value / top) * PLOT_HEIGHT

    sealed, final = dict(points)[SEAL], points[-1][1]
    parts = [f'<rect x="{x(SEAL):.1f}" y="{TOP}" width="{x(last) - x(SEAL):.1f}" height="{PLOT_HEIGHT}" '
             f'fill="{colors["band"]}"/>',
             text((x(SEAL) + x(last)) / 2, TOP + 16, "Sealed", fill=colors["secondary"], anchor="middle"),
             text((x(SEAL) + x(last)) / 2, TOP + 31, "holdout", fill=colors["secondary"], anchor="middle")]
    for value in range(0, top + 1, 25):
        parts.append(line(LEFT, y(value), LEFT + PLOT_WIDTH, y(value), colors["grid"] if value else colors["axis"]))
        parts.append(text(LEFT - 10, y(value) + 4, f"{value}%", fill=colors["muted"], anchor="end", numbers=True))
    for year in range(first.year, last.year + 1):
        parts.append(text(x(dt.date(year, 1, 1)), TOP + PLOT_HEIGHT + 22, str(year), fill=colors["muted"],
                          anchor="middle", numbers=True))
    parts.append(path([(x(day), y(value)) for day, value in points], colors))
    parts += [marker(x(SEAL), y(sealed), colors), marker(x(last), y(final), colors),
              text(x(SEAL) - 10, y(sealed) - 12, f"{sealed:+.1f}% by Sep 2025", fill=colors["primary"], size=13,
                   anchor="end", weight=600),
              text(x(last) + 12, y(final) + 5, f"{final:+.1f}%", fill=colors["primary"], size=13, weight=600),
              text(x(last) + 12, y(final) + 23, f"{final - sealed:+.1f}% in the", fill=colors["secondary"]),
              text(x(last) + 12, y(final) + 39, "sealed year", fill=colors["secondary"])]
    return document(colors, "The strongest finalist, before and after its sealed year",
                    "Spark: cumulative return on a fixed stake, by month, with fills at funding times taken 60 s late",
                    f"Line chart. The spark strategy climbs to {sealed:+.1f}% over the 2020-2025 search period, "
                    f"then loses {sealed - final:.1f} points in the sealed holdout year to end at {final:+.1f}%.",
                    parts)


def luck_chart(colors):
    settings = json.loads((ROOT / "plans/protocol-settings.json").read_text())

    def bar(trials):
        return sharpe_bar(trials, SEARCH_DAYS, dsr_threshold=settings["dsr_threshold"],
                          annualization_days=settings["annualization_days"])

    top, decades = 2.5, 4

    def x(trials):
        return LEFT + math.log10(trials) / decades * PLOT_WIDTH

    def y(value):
        return TOP + (1 - value / top) * PLOT_HEIGHT

    parts = []
    for step in range(6):
        value = step / 2
        parts.append(line(LEFT, y(value), LEFT + PLOT_WIDTH, y(value), colors["grid"] if step else colors["axis"]))
        parts.append(text(LEFT - 10, y(value) + 4, f"{value:.1f}", fill=colors["muted"], anchor="end", numbers=True))
    for power in range(decades + 1):
        parts.append(text(x(10 ** power), TOP + PLOT_HEIGHT + 22, f"{10 ** power:,}", fill=colors["muted"],
                          anchor="middle", numbers=True))
    parts.append(text(LEFT + PLOT_WIDTH / 2, TOP + PLOT_HEIGHT + 44, "Strategies tested (log scale)",
                      fill=colors["muted"], anchor="middle"))
    trials = sorted({round(10 ** (step / 50)) for step in range(decades * 50 + 1)})
    parts.append(path([(x(count), y(bar(count))) for count in trials], colors))
    for count, label in ((1, "1 idea"), (20, "20, a small study"), (2001, "2,001, this project")):
        value = bar(count)
        parts += [marker(x(count), y(value), colors),
                  text(x(count) + 10, y(value) + 20, f"{label}: {value:.2f}", fill=colors["primary"], size=13)]
    return document(colors, "Every strategy tested raises the bar for the next one",
                    "Annualized alpha Sharpe needed to pass G1 (Deflated Sharpe 0.8) on 5.75 years of daily returns",
                    f"Line chart on a log scale. One strategy needs an alpha Sharpe of {bar(1):.2f}, twenty need "
                    f"{bar(20):.2f}, and this project's 2,001 need {bar(2001):.2f}.", parts)


def main():
    for theme, colors in THEMES.items():
        (HERE / f"spark-{theme}.svg").write_text(spark_chart(colors))
        (HERE / f"luck-bar-{theme}.svg").write_text(luck_chart(colors))


if __name__ == "__main__":
    main()
