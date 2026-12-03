"""Lecture-style rolling returns and seed-level bootstrap intervals, plus the selection and test figures."""

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from artifacts import same_artifact
from study import (
    ROOT,
    DEFAULT_ROOT,
    MODELS,
    METHODS,
    SEEDS,
    RATES,
    TEST,
    rate_tag,
    train_root,
    read_run,
    weights,
    visual,
)
from fit import outcomes, signature
from run import train_scenes

DISPLAY = {"smolvla": "SmolVLA", "act": "ACT", "diffusion": "Diffusion Policy"}
COLORS = ["#2868B1", "#B34C28", "#268765"]
BOOT_SEED = 5300
WINDOW = 20
FIG = ROOT / "figures"


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def finish(fig, name):
    FIG.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(
            FIG / f"{name}.{ext}", dpi=195, bbox_inches="tight", facecolor="white"
        )
    plt.close(fig)


def appearance():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#283745",
            "axes.titleweight": "bold",
            "axes.axisbelow": True,
            "axes.edgecolor": "#8895A0",
            "xtick.color": "#425362",
            "ytick.color": "#425362",
            "grid.color": "#DAE1E6",
            "grid.linewidth": 0.6,
            "pdf.fonttype": 42,
        }
    )


def bootstrap(y, draw):
    return np.percentile(y[draw].mean(axis=1), [2.5, 97.5], axis=0)


def selection_plot(selection):
    appearance()
    fig, axes = plt.subplots(
        1, 4, figsize=(12, 3.55), sharey=True, layout="constrained"
    )
    chosen = RATES.index(selection["chosen"])
    for ax, model in zip(axes, MODELS):
        for j, method in enumerate(METHODS):
            counts = [
                selection["cells"][model + "_" + method][rate_tag(lr)] for lr in RATES
            ]
            ax.plot(
                range(3),
                np.array(counts) * 100 / 32,
                marker=("o", "s")[j],
                ls=("-", "--")[j],
                color=COLORS[j],
                label=method.upper(),
            )
        ax.set_title(DISPLAY[model])
    total_ax = axes[-1]
    denomin = len(MODELS) * len(METHODS) * 32
    counts = [
        sum(cell[rate_tag(lr)] for cell in selection["cells"].values()) for lr in RATES
    ]
    scores = np.asarray(counts) * 100 / denomin
    total_ax.plot(range(3), scores, color="#344C59", marker="o", lw=1.5)
    total_ax.scatter(chosen, scores[chosen], s=65, color="#268765", zorder=4)
    for idx, count in enumerate(counts):
        total_ax.annotate(
            f"{count}/{denomin}",
            (idx, scores[idx]),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    total_ax.set_title("Six-cell selection score")
    for ax in axes:
        ax.axvline(chosen, color="#677582", ls=":", lw=1.1)
        ax.set_xticks(range(3), ["0.001", "0.002", "0.004"])
        ax.set_xlim(-0.32, 2.32)
        ax.grid(axis="y")
    axes[0].set_ylabel("Validation serving success (%)")
    axes[2].legend(loc="best", frameon=False)
    fig.supxlabel(
        "Actor learning rate  |  dotted line shows the common validation choice",
        fontsize=10,
    )
    fig.suptitle("One-update screen on the same 32 validation layouts", weight="bold")
    finish(fig, "learning_rate")


def training_curve(model, method, seed, lr, rounds=3):
    folder = train_root(model, seed, lr)
    values = []
    lengths = []
    boundaries = []
    budget = []
    for i in range(1, rounds + 1):
        meta = json.loads((folder / "models" / f"{method}_{i}.json").read_text())
        assert meta.get("actor_lr", 0.002) == lr and meta["episodes"] == 128
        budget.append(meta)
        group = "shared" if i == 1 else method
        checks = {}
        for rep in range(4):
            for scene in train_scenes(i):
                d = folder / f"learn{i}" / f"{group}_r{rep}" / str(scene)
                p = d / f"policy43_scene{scene}.json"
                result = json.loads(p.read_text())
                assert same_artifact(result.get("visual_checkpoint"), visual(model))
                assert (
                    result["residual_noise_seed"] == seed * 10000 + i * 100 + rep
                    and result["train_seed"] == 43
                )
                previous = folder / "models" / f"{method}_{i - 1}.pt" if i > 1 else None
                assert same_artifact(result.get("residual_checkpoint"), previous)
                assert (
                    result["max_change_outside_lift"] == 0
                    and result["expert_mode"] is None
                )
                assert checks.setdefault(scene, signature(result)) == signature(result)
                trace = np.load(d / (p.stem + "_lift.npy"))
                for lane, row in enumerate(result["scenes"]):
                    values.append(float(outcomes(row, trace[:, lane]).sum()))
                    lengths.append(row["steps"])
        assert sum(lengths[-128:]) == meta["environment_steps"]
        boundaries.append(sum(lengths))
    assert len(values) == 128 * rounds
    return dict(returns=values, steps=lengths, boundaries=boundaries, rounds=budget)


def curves_plot(curves, models=MODELS, figure_name="seed_learning_curves"):
    appearance()
    if len(models) == 1:
        fig, panels = plt.subplots(
            1, 2, figsize=(9.5, 3.9), sharex=True, sharey=True, layout="constrained"
        )
        axes = panels[:, None]
    else:
        fig, axes = plt.subplots(
            2,
            len(models),
            figsize=(12, 6.3),
            sharex=True,
            sharey=True,
            layout="constrained",
        )
    draw = np.random.default_rng(BOOT_SEED).integers(
        0, len(SEEDS), size=(10000, len(SEEDS))
    )
    for row, method in enumerate(METHODS):
        for col, model in enumerate(models):
            ax = axes[row, col]
            series = []
            for color, seed in zip(COLORS, SEEDS):
                run = curves[model][method][str(seed)]
                x = np.cumsum(run["steps"])[WINDOW - 1 :] / 1000
                y = np.convolve(run["returns"], np.ones(WINDOW) / WINDOW, mode="valid")
                series.append((x, y))
                ax.plot(x, y, color=color, alpha=0.70, lw=0.8)
            grid = np.linspace(
                max(x[0] for x, y in series), min(x[-1] for x, y in series), 200
            )
            ys = np.array([np.interp(grid, x, y) for x, y in series])
            lo, hi = bootstrap(ys, draw)
            ax.fill_between(grid, lo, hi, color="#97BBDD", alpha=0.26, lw=0)
            ax.plot(grid, ys.mean(0), color="#19374E", lw=1.65)
            for i in (0, 1):
                where = (
                    np.mean(
                        [curves[model][method][str(s)]["boundaries"][i] for s in SEEDS]
                    )
                    / 1000
                )
                ax.axvline(where, c="#657480", ls=":", lw=0.8)
            ax.set_title(f"{DISPLAY[model]}  /  {method.upper()}")
            ax.grid(axis="y")
            ax.set_ylim(0, 1.8)
            if row == 1 or len(models) == 1:
                ax.set_xlabel("Environment steps (thousands)")
            if col == 0 and (len(models) > 1 or row == 0):
                ax.set_ylabel("Training return\n(20-episode mean)")
    handles = [
        Line2D([0], [0], color=c, label=f"Seed {s}") for c, s in zip(COLORS, SEEDS)
    ]
    handles.append(
        Line2D(
            [0], [0], color="#19374E", lw=2, label="Mean with 95% seed bootstrap band"
        )
    )
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle("Same configuration, different RL seeds", weight="bold")
    finish(fig, figure_name)


def evaluation(lr):
    results = {}
    refs = {}
    draw = np.random.default_rng(BOOT_SEED).integers(
        0, len(SEEDS), size=(10000, len(SEEDS))
    )
    for model in MODELS:
        base = []
        result = {}
        for scene in TEST:
            run, sig = read_run("test", model, "base", scene, None)
            assert refs.setdefault(scene, sig) == sig
            base += run["scenes"]
        for method in METHODS:
            per = {}
            for seed in SEEDS:
                rows = []
                eligible = 0
                for scene in TEST:
                    run, sig = read_run(
                        "test",
                        model,
                        f"{method}{seed}",
                        scene,
                        weights(model, seed, method, lr),
                    )
                    assert refs[scene] == sig and run["max_change_outside_lift"] == 0
                    rows += run["scenes"]
                    eligible += run["lift_command_counts"]["eligible_steps"]
                a = np.array([v["milestones"]["strict_served"] >= 0 for v in base])
                b = np.array([v["milestones"]["strict_served"] >= 0 for v in rows])
                per[str(seed)] = dict(
                    strict=int(b.sum()),
                    lift=sum(v["milestones"]["level_lift10"] >= 0 for v in rows),
                    grasp=sum(v["milestones"]["grasp"] >= 0 for v in rows),
                    spill=sum(v["first_spill_step"] >= 0 for v in rows),
                    gained=int((~a & b).sum()),
                    lost=int((a & ~b).sum()),
                    eligible_steps=eligible,
                )
            y = np.array([r["strict"] for r in per.values()]) * 100 / len(base)
            result[method] = dict(
                seeds=per, mean=float(y.mean()), ci=bootstrap(y, draw).tolist()
            )
        assert len(base) == 64
        results[model] = dict(
            base=sum(v["milestones"]["strict_served"] >= 0 for v in base), **result
        )
    return results


def test_plot(results):
    appearance()
    fig, axes = plt.subplots(
        1, 3, figsize=(10.5, 3.7), sharey=True, layout="constrained"
    )
    for model, ax in zip(MODELS, axes):
        d = results[model]
        ax.axhline(
            d["base"] * 100 / 64, ls="--", lw=1.4, c="#697785", label="Frozen baseline"
        )
        for j, method in enumerate(METHODS):
            m = d[method]
            lo, hi = m["ci"]
            avg = m["mean"]
            ax.errorbar(
                j,
                avg,
                yerr=[[max(0, avg - lo)], [max(0, hi - avg)]],
                fmt="D",
                color="#152F44",
                capsize=5,
                zorder=3,
            )
            for k, seed in enumerate(SEEDS):
                ax.scatter(
                    j + (-0.14, -0.07, 0.12)[k],
                    m["seeds"][str(seed)]["strict"] * 100 / 64,
                    s=38,
                    c=COLORS[k],
                    zorder=4,
                )
        ax.set_title(DISPLAY[model])
        ax.set_xticks([0, 1], ["PPO", "GRPO"])
        ax.set_xlim(-0.4, 1.4)
        ax.grid(axis="y")
    axes[0].set_ylabel("Strict serving success on 64 layouts (%)")
    hi = max(max(d[m]["ci"][1] for m in METHODS) for d in results.values())
    axes[0].set_ylim(
        -2, max(10, hi, max(v["base"] * 100 / 64 for v in results.values())) + 6
    )
    handles = [
        Line2D([], [], marker="o", ls="none", color=c, label=f"Seed {s}")
        for c, s in zip(COLORS, SEEDS)
    ]
    handles.extend(
        [
            Line2D([], [], marker="D", c="#152F44", label="Mean and 95% seed CI"),
            Line2D([], [], ls="--", c="#697785", label="Frozen baseline"),
        ]
    )
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False)
    fig.suptitle("Final checkpoint on unseen layouts, exploration off", weight="bold")
    finish(fig, "seed_test")


def write_curves(lr):
    curves = {
        n: {m: {str(s): training_curve(n, m, s, lr) for s in SEEDS} for m in METHODS}
        for n in MODELS
    }
    dump(ROOT / "curves.json", curves)
    curves_plot(curves)


def record_note(selection, results):
    note = Path("experiment_note/experiment_53.md")
    heading = "## 측정 결과"
    if heading in note.read_text().splitlines():
        return
    lines = [
        "",
        heading,
        "",
        "### 공통 actor 학습률 선정",
        "",
        "각 칸은 파일럿 시드 53으로 한 라운드 학습한 뒤 검증 장면 32개에서 성공한 횟수다.",
        "",
        "| 모델 | 방법 | 0.001 | 0.002 | 0.004 |",
        "|---|---|---:|---:|---:|",
    ]
    for model in MODELS:
        for method in METHODS:
            counts = selection["cells"][f"{model}_{method}"]
            cells = " | ".join(str(counts[rate_tag(lr)]) for lr in RATES)
            lines.append(f"| {DISPLAY[model]} | {method.upper()} | {cells} |")
    total = " | ".join(str(selection["totals"][str(lr)]) for lr in RATES)
    lines.extend(
        [
            f"| 전체 성공 수 / 192 | | {total} |",
            "",
            f"사전에 정한 동률 기준에 따라 공통 학습률을 {selection['chosen']}로 정했다.",
            "",
            "### 새 장면 64개에서의 엄격 서빙",
            "",
            "| 시각 정책 | RL 없음 | 방법 | 시드 42 | 시드 51 | 시드 52 | 평균 성공률 | RL 없음 대비 변화 | 95% 시드 구간 |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for model, data in results.items():
        for method in METHODS:
            cell = data[method]
            scores = " | ".join(
                str(cell["seeds"][str(seed)]["strict"]) for seed in SEEDS
            )
            lo, hi = cell["ci"]
            delta = Decimal(str(cell["mean"] - 100 * data["base"] / 64)).quantize(
                Decimal("0.1"), rounding=ROUND_HALF_UP
            )
            lines.append(
                f"| {DISPLAY[model]} | {data['base']}/64 | {method.upper()} | {scores} | "
                f"{cell['mean']:.1f}% | {delta:+.1f}%p | {lo:.1f}–{hi:.1f}% |"
            )
    lines.extend(
        [
            "",
            "[학습률 검증 그림](../runs/baseline_rl_53/figures/learning_rate.pdf) · "
            "[시드별 학습 보상](../runs/baseline_rl_53/figures/seed_learning_curves.pdf) · "
            "[최종 성공률](../runs/baseline_rl_53/figures/seed_test.pdf)",
            "",
            "[후보별 검증 수치](../runs/baseline_rl_53/selection.json) · "
            "[시드별 원자료와 실제 환경 스텝 수](../runs/baseline_rl_53/curves.json) · "
            "[최종 집계와 장면별 개선·퇴행 수](../runs/baseline_rl_53/results.json)",
            "",
        ]
    )
    with note.open("a") as stream:
        stream.write("\n".join(lines))


def main():
    selection = json.loads((ROOT / "selection.json").read_text())
    lr = selection["chosen"]
    selection_plot(selection)
    write_curves(lr)
    results = evaluation(lr)
    dump(
        ROOT / "results.json",
        dict(learning_rate=lr, scenes=TEST, seeds=SEEDS, results=results),
    )
    test_plot(results)
    if ROOT == DEFAULT_ROOT:
        record_note(selection, results)
    print("results", json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
