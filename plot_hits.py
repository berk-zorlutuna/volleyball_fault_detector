"""Plot the simulated accelerometer signature of every hit type, with the detector's verdict.

Run: python plot_hits.py   ->  docs/hit-signatures.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from detector import Params, RuleEngine, segment
from simulator import FS, Timeline, half_sine, plateau, double_pulse, legal_two_hand_set

P = Params()
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
LEGAL_C, FAULT_C = "#257de0", "#dc3c3d"
WINDOW_MS = 220

# (title, contact pulses with flight time after each, legal by FIVB?)
HITS = [
    ("Spike", [(half_sine(9, 140), 0)], True),
    ("Forearm dig", [(half_sine(30, 15), 0)], True),
    ("Two-hand set", [(legal_two_hand_set(20, 18, 3), 0)], True),
    ("Catch / carry", [(plateau(90, 5), 0)], False),
    ("Double touch, one contact", [(double_pulse(4, 20, 18), 0)], False),
    ("Double touch, two contacts", [(half_sine(12, 20), 150), (half_sine(10, 15), 0)], False),
]


def run(pulses, seed):
    """A legal pass first (so the hit is the team's 2nd contact), then the hit under test."""
    tl = Timeline(seed, noise_g=0.3).flight(500).contact(half_sine(10, 40)).flight(900)
    t0 = tl.t
    for pulse, gap in pulses:
        tl.contact(pulse)
        if gap:
            tl.flight(gap)
    tl.flight(WINDOW_MS)
    sig = tl.signal()
    eng = RuleEngine(P)
    decisions = [eng.on_contact(c) for c in segment(sig, P)]
    return sig, t0, decisions[1:]


def main(out="docs/hit-signatures.png"):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, facecolor=SURFACE)
    for ax, (title, pulses, legal), seed in zip(axes.flat, HITS, range(len(HITS))):
        sig, t0, decs = run(pulses, seed)
        i0 = int((t0 - 0.02) * FS)
        seg = sig[i0:i0 + int(WINDOW_MS * FS / 1000)]
        t = (np.arange(len(seg)) / FS - 0.02) * 1000
        color = LEGAL_C if legal else FAULT_C
        for d in decs:  # contacts the detector found
            ax.axvspan((d.contact.start - t0) * 1000, (d.contact.end - t0) * 1000,
                       color=GRID, zorder=0, lw=0)
        ax.plot(t, seg, color=color, lw=2, zorder=3)
        ax.axhline(P.start_g, color=INK2, lw=1, ls=(0, (4, 3)), zorder=2)
        ax.text(150, P.start_g, f"{P.start_g:g} g threshold", color=INK2,
                fontsize=8, ha="right", va="bottom")
        verdict = next((d.fault.value for d in decs if d.fault.value != "LEGAL"), "LEGAL")
        mark = "✓" if verdict == "LEGAL" else "✗"
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=22)
        ax.text(0, 1.04, f"{mark} Detector: {verdict.replace('_', ' ')}   ·   peak {seg.max():.0f} g",
                transform=ax.transAxes, fontsize=9.5, color=INK2)
        ax.set_ylim(0, seg.max() * 1.15)
        ax.set_xlim(-20, WINDOW_MS - 20)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(length=0)
    for ax in axes[1]:
        ax.set_xlabel("Time from contact start (ms)")
    for ax in axes[:, 0]:
        ax.set_ylabel("|acceleration| at ball centre (g)")
    fig.text(0.01, 0.985, "Legal hits are short sharp pulses; faults are long, low or split",
             fontsize=15, fontweight="bold", va="top")
    fig.text(0.01, 0.945, "Simulated accelerometer signal (1 600 Hz, 0.3 g noise). Top row legal "
             "(blue), bottom row faults (red). Grey band = contact found by the detector. "
             "Y-scales differ per panel.", fontsize=10, color=INK2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.92), h_pad=3)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print("wrote", out)


if __name__ == "__main__":
    main()
