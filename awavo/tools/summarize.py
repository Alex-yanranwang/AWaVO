"""Summarize two complete four-task sweeps. No paper values enter these data."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

TASKS = ("cartpole", "acrobot", "guard-walker", "guard-drone")
MODES = ("gae", "direct")
PHASES = ("initial", "final", "selected")
NAMES = dict(zip(TASKS, ("CartPole", "Acrobot", "Walker", "Drone")))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load(root):
    data = []
    for mode in MODES:
        for task in TASKS:
            for seed in range(10):
                folder = root / mode / task / f"seed{seed}"
                r = json.loads((folder / "results.json").read_text())
                cfg = json.loads((folder / "config.json").read_text())
                if (r["env"], r["seed"], cfg["cfg"].get("estimator", "gae")) != (task, seed, mode):
                    raise ValueError(f"Unexpected run metadata in {folder}")
                for phase in PHASES:
                    row = r[phase]
                    meets = all(row[f"cost{i+1}"] <= b for i, b in enumerate(cfg["limits"]))
                    data.append(dict(mode=mode, task=task, phase=phase, seed=seed, steps=r["steps"],
                                     train_episodes=r["episodes"], test_episodes=r["test_episodes"],
                                     checkpoint_episode={"initial": 0, "final": r["episodes"],
                                                         "selected": r["selected_episode"]}[phase],
                                     mean_costs_within_limits=int(meets), **row))
    return data


def summarize(rows):
    lines = ["| Method | Task | Model | Cumulative return ± SD | Constraint 1 | Constraint 2 | Seeds within limits | Episodes within limits |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    summary = []
    for mode in MODES:
        for task in TASKS:
            for phase in PHASES:
                part = [r for r in rows if (r["mode"], r["task"], r["phase"]) == (mode, task, phase)]
                vals = dict(mode=mode, task=task, phase=phase, seeds=len(part),
                            seeds_within_limits=sum(r["mean_costs_within_limits"] for r in part))
                for key in ["return", "cost1", "cost2", "discounted_cost1", "discounted_cost2",
                            "feasible_fraction", "steps"]:
                    if key in part[0]:
                        x = [r[key] for r in part]
                        vals[key] = mean(x)
                        vals[key+"_sd"] = stdev(x)
                c2 = f"{vals['cost2']:.2f}" if "cost2" in vals else "—"
                lines.append(f"| {mode} | {NAMES[task]} | {phase} | {vals['return']:.2f} ± "
                             f"{vals['return_sd']:.2f} | {vals['cost1']:.2f} | {c2} | "
                             f"{vals['seeds_within_limits']}/10 | {vals['feasible_fraction']:.1%} |")
                summary.append(vals)
    return summary, lines


def chart(rows, dest):
    """Show the actual distribution of test scores rather than smoothed curves."""
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="810" viewBox="0 0 1100 810">',
           '<rect width="1100" height="810" fill="#f5f6f7"/>',
           '<g font-family="Arial,Helvetica,sans-serif" fill="#1f303f">']
    def label(x, y, value, size=14, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{value}</text>')
    label(35, 46, "AWaVO cumulative returns on the test set", 27, 700)
    label(35, 76, "One dot per training seed. The vertical tick marks the mean. All returns use the original task units.", 16)
    for i, task in enumerate(TASKS):
        x = 28 + (i % 2) * 530
        y = 103 + (i // 2) * 329
        svg.append(f'<rect x="{x}" y="{y}" width="514" height="313" fill="white" rx="9"/>')
        label(x+20, y+34, NAMES[task], 20, 700)
        scores = [r["return"] for r in rows if r["task"] == task]
        low, high = min(0., min(scores)), max(0., max(scores))
        label(x+157, y+60, f"{low:.2f}", 12)
        label(x+418, y+60, f"{high:.2f}", 12, anchor="end")
        label(x+488, y+60, "Mean", 12, 700, "end")
        for m, mode in enumerate(MODES):
            color = ("#06786f", "#8641ae")[m]
            for j, phase in enumerate(PHASES):
                at = y+85+34*j+113*m
                vals = [r["return"] for r in rows if (r["mode"], r["task"], r["phase"]) == (mode, task, phase)]
                label(x+19, at+5, ("GAE", "Direct")[m] if j==0 else "", 14, 700)
                label(x+78, at+5, phase)
                label(x+489, at+5, f"{mean(vals):.2f}", 14, 700, "end")
                def coord(v):
                    return x+158+260*(v-low)/max(high-low, 1e-6)
                svg.append(f'<path d="M{x+158} {at}h260" stroke="#d7e0e1"/>')
                for seed, val in enumerate(vals):
                    svg.append(f'<circle cx="{coord(val):.2f}" cy="{at+(seed%5-2)*3}" r="3.6" fill="{color}" opacity=".67"><title>Seed {seed}, {val:.3f}</title></circle>')
                svg.append(f'<path d="M{coord(mean(vals)):.2f} {at-11}v22" stroke="#132e3b" stroke-width="2.3"/>')
    label(34, 789, "Checkpoint selection uses validation returns and constraint values. GUARD runs use 8,000 steps per seed.", 15)
    dest.write_text("\n".join(svg + ["</g></svg>"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=Path("evidence"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = load(args.root)
    summary, lines = summarize(data)
    write_csv(args.out / "seeds.csv", data)
    write_csv(args.out / "summary.csv", summary)
    chart(data, args.out / "returns.svg")
    (args.out / "metrics.md").write_text("# Test metrics\n\n"
        "Cumulative return is the mean ± sample standard deviation across ten training seeds. "
        "Constraint values are mean undiscounted episode costs. See the "
        "[reproduction report](https://github.com/Alex-yanranwang/AWaVO/blob/main/awavo/REPORT.md) "
        "for the task definitions and evaluation protocol.\n\n"
        + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
