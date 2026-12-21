"""Render recorded Popgen/Commute-v0 episodes as an animated SVG.

Nothing is drawn by hand: the script runs two real episodes on the same DEV
seed, one with the free-flow ``shortest_path`` heuristic and one with the
privileged ``oracle``, and records, tick by tick, every background commuter's
position and every road segment's load from the environment. The background
does not react to the focal agent, so both episodes share it exactly (the
script checks this). The output is plain SVG with SMIL animation.

    python examples/python/render_commute_svg.py --seed 4 --out docs/assets/commute.svg
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from popgen_gym import make_env, seeds
from popgen_gym.policies import COMMUTE_POLICIES

MARGIN, SCALE = 30, 0.9  # px around the map; px per metre
FOCAL = {"shortest_path": "#d1495b", "oracle": "#2e86ab"}
LABEL = {"shortest_path": "free-flow shortest path", "oracle": "optimal (privileged oracle)"}


def record(seed: int, policy_name: str):
    env = make_env("Commute")
    policy = COMMUTE_POLICIES[policy_name]
    rng = np.random.default_rng(seed)
    obs, info = env.reset(seed=seed)
    total, done = 0.0, False
    while not done:
        obs, r, done, _, info = env.step(policy(env, obs, rng))
        total += r
    return env, info, total


def load_colour(ratio: float) -> str:
    """Light grey (free) to amber to dark red (several times capacity)."""
    stops = [(0.0, (205, 209, 214)), (0.75, (240, 176, 60)), (1.5, (214, 96, 40)), (3.0, (140, 20, 30))]
    r = min(max(ratio, 0.0), stops[-1][0])
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if r <= b:
            f = (r - a) / (b - a)
            return "#%02x%02x%02x" % tuple(round(x + (y - x) * f) for x, y in zip(ca, cb))
    return "#%02x%02x%02x" % stops[-1][1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("docs/assets/commute.svg"))
    ap.add_argument("--fps", type=float, default=6.0, help="ticks per second of animation")
    args = ap.parse_args()
    seeds.check_not_sealed(args.seed, "rendering")

    runs = {name: record(args.seed, name) for name in ("shortest_path", "oracle")}
    env = runs["oracle"][0]
    end = max(info["tick"] for _, info, _ in runs.values()) + 4
    frames = list(range(end + 1))
    bg = {name: [e.positions_at(t)[1:] for t in frames] for name, (e, _, _) in runs.items()}
    assert bg["shortest_path"] == bg["oracle"], "background should not depend on the focal agent"

    m = env.map()
    w, h = m["size"]
    W, H = w * SCALE + 2 * MARGIN, h * SCALE + 2 * MARGIN + 96
    X = lambda x: MARGIN + x * SCALE  # noqa: E731
    Y = lambda y: MARGIN + 44 + y * SCALE  # noqa: E731
    dur = f"{len(frames) / args.fps:.2f}s"
    home, dest, deadline = env.trip()
    nodes = m["nodes"]

    # Undirected load per segment per frame (both directions, relative to capacity).
    seg_load = {}
    for t in frames:
        for a, b, load, cap in env.loads_at(t):
            key = (min(a, b), max(a, b))
            seg_load.setdefault(key, [0.0] * len(frames))[t] += load / cap

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:.0f} {H:.0f}" width="{W:.0f}" '
        f'height="{H:.0f}" font-family="system-ui, -apple-system, Segoe UI, sans-serif">',
        f'<rect width="100%" height="100%" fill="#fbfbfa"/>',
        f'<text x="{MARGIN}" y="22" font-size="14" font-weight="600" fill="#1f2328">'
        f"Popgen/Commute-v0, dev seed {args.seed}: one rush hour, two recorded trips</text>",
        f'<text x="{MARGIN}" y="40" font-size="11" fill="#57606a">{len(bg["oracle"][0])} background '
        f"commuters (grey) head for the centre; roads shade from grey to dark red with load.</text>",
    ]
    for (a, b), loads in sorted(seg_load.items()):
        (x0, y0), (x1, y1) = nodes[a], nodes[b]
        arterial = any(s[:4] == (x0, y0, x1, y1) and s[4] for s in m["segments"])
        cols = ";".join(load_colour(v) for v in loads)
        out.append(
            f'<line x1="{X(x0):.1f}" y1="{Y(y0):.1f}" x2="{X(x1):.1f}" y2="{Y(y1):.1f}" '
            f'stroke-width="{7 if arterial else 3.5}" stroke-linecap="round" stroke="{load_colour(loads[0])}">'
            f'<animate attributeName="stroke" values="{cols}" dur="{dur}" calcMode="discrete" '
            f'repeatCount="indefinite"/></line>'
        )
    for k, (x, y) in [("home", nodes[home]), ("destination", nodes[dest])]:
        out.append(f'<rect x="{X(x) - 7:.1f}" y="{Y(y) - 7:.1f}" width="14" height="14" rx="3" fill="none" '
                   f'stroke="#1f2328" stroke-width="2"/>')
        out.append(f'<text x="{X(x) + 10:.1f}" y="{Y(y) - 9:.1f}" font-size="11" fill="#1f2328">{k}</text>')
    for i in range(len(bg["oracle"][0])):
        xs = ";".join(f"{X(p[i][0]):.0f}" for p in bg["oracle"])
        ys = ";".join(f"{Y(p[i][1]):.0f}" for p in bg["oracle"])
        out.append(
            f'<circle r="2.4" fill="#6e7781" fill-opacity="0.75">'
            f'<animate attributeName="cx" values="{xs}" dur="{dur}" repeatCount="indefinite"/>'
            f'<animate attributeName="cy" values="{ys}" dur="{dur}" repeatCount="indefinite"/></circle>'
        )
    legend_y = H - 30
    for name, (e, info, total) in runs.items():
        path = [e.positions_at(t)[0] for t in frames]
        pts = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in path)
        out.append(f'<polyline points="{pts}" fill="none" stroke="{FOCAL[name]}" stroke-width="2" '
                   f'stroke-dasharray="4 3" stroke-opacity="0.8"/>')
        xs = ";".join(f"{X(x):.1f}" for x, _ in path)
        ys = ";".join(f"{Y(y):.1f}" for _, y in path)
        out.append(
            f'<circle r="6" fill="{FOCAL[name]}" stroke="#fff" stroke-width="1.5">'
            f'<animate attributeName="cx" values="{xs}" dur="{dur}" repeatCount="indefinite"/>'
            f'<animate attributeName="cy" values="{ys}" dur="{dur}" repeatCount="indefinite"/></circle>'
        )
        status = f"arrives tick {info['tick']}" if info["arrived"] else "does not arrive"
        out.append(f'<circle cx="{MARGIN + 6}" cy="{legend_y - 4}" r="6" fill="{FOCAL[name]}"/>')
        out.append(f'<text x="{MARGIN + 16}" y="{legend_y}" font-size="11.5" fill="#1f2328">{LABEL[name]}: '
                   f'{status} (deadline {deadline}), return {total:.0f}</text>')
        legend_y += 18
    bar_w = W - 2 * MARGIN
    out.append(f'<rect x="{MARGIN}" y="{H - 56}" width="{bar_w:.0f}" height="3" fill="#d0d7de"/>')
    out.append(f'<rect x="{MARGIN}" y="{H - 56}" width="0" height="3" fill="#57606a">'
               f'<animate attributeName="width" values="0;{bar_w:.0f}" dur="{dur}" repeatCount="indefinite"/></rect>')
    dl = MARGIN + bar_w * deadline / end
    out.append(f'<line x1="{dl:.1f}" y1="{H - 61}" x2="{dl:.1f}" y2="{H - 50}" stroke="#1f2328" stroke-width="1.5"/>')
    out.append(f'<text x="{dl + 4:.1f}" y="{H - 60}" font-size="10" fill="#57606a">deadline</text>')
    out.append("</svg>")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(out) + "\n")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KiB, {len(frames)} frames)")  # not-a-seed
    for name, (_, info, total) in runs.items():
        print(f"  {name}: arrived={info['arrived']} tick={info['tick']} return={total:.1f}")


if __name__ == "__main__":
    main()
