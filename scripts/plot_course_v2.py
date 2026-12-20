"""Generate cost and quality plots from the verified three-group experiment."""
import argparse
import json
from pathlib import Path

from scitrail.course import SNAPSHOT, load

ROOT = Path(__file__).resolve().parent.parent
NAMES = {"small": "全小", "large": "全大", "mixed": "混合"}
COLORS = {"small": "#2d618c", "large": "#ad542a", "mixed": "#05705b"}
FONTS = "'Microsoft YaHei','Noto Sans CJK SC',sans-serif"



def plot(modes, key, title):
    x0, y0, width, height = 65, 224, 450, 178
    max_x = max(.1, max(r["cost_cny"] for r in modes.values()) * 1.18)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="560" height="285" viewBox="0 0 560 285" role="img">',
             f'<title>{title}</title><rect width="560" height="285" fill="white"/>',
             f'<g font-family="{FONTS}" fill="#25394c" font-size="13">',
             f'<text x="65" y="23" font-size="18" font-weight="700">{title}</text>']
    for i in range(5):
        y = y0 - i * height / 4
        x = x0 + i * width / 4
        parts += [f'<path d="M{x0} {y}h{width}" stroke="#dbe4eb"/>',
                  f'<text x="57" y="{y+5}" text-anchor="end">{25*i}%</text>',
                  f'<text x="{x}" y="{y0+23}" text-anchor="middle">{max_x*i/4:.2f}</text>']
    parts += [f'<path d="M{x0} {y0-height}v{height}h{width}" fill="none" stroke="#8295a6"/>',
              '<text x="290" y="272" text-anchor="middle">云端费用（元，按公开单价折算）</text>']
    for i, (mode, name) in enumerate(NAMES.items()):
        row = modes[mode]
        x = x0 + row["cost_cny"] / max_x * width
        y = y0 - row[key] * height
        color = COLORS[mode]
        anchor = "end" if x > 400 else "start"
        offset = -7 if x > 400 else 7
        label_y = y - (12 if i != 2 else 27)
        parts += [f'<circle cx="{x}" cy="{y}" r="5.5" fill="{color}" stroke="white" stroke-width="1"/>',
                  f'<text x="{x+offset}" y="{label_y}" text-anchor="{anchor}" fill="{color}" font-weight="700">'
                  f'{name} {row[key]:.1%}</text>']
    return "\n".join([*parts, "</g></svg>"])


def charts(delivery, modes, expected_cases):
    if expected_cases <= 0 or modes.keys() != NAMES.keys() or any(
            row["finished"] != expected_cases for row in modes.values()):
        raise ValueError(f"Plots require {expected_cases} completed trajectories per group.")
    for filename, key, label in (("cost-success.svg", "task_success_rate", "开销 vs. 任务成功率"),
                                  ("cost-memory.svg", "memory_f1", "开销 vs. 记忆一致性")):
        (delivery / filename).write_text(plot(modes, key, label), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "runs/course-v2")
    directory = parser.parse_args().results
    summary = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    charts(directory, summary["modes"], len(load(SNAPSHOT)))
