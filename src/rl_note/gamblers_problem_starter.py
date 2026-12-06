"""Sutton & Barto Exercise 4.9. Fill in TODOs 1–4.

Install NumPy and Matplotlib. Then run:
    python gamblers_problem_starter.py
    python gamblers_problem_starter.py --save gambler.png
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

GOAL = 100
CAPITALS = range(1, GOAL)
HEAD_PROBS = (0.25, 0.55)
THETAS = (1e-4, 1e-8, 1e-12)
TIE_ATOL = 1e-12


def legal_stakes(capital):
    """Return the feasible positive integer stakes in ascending order."""
    # TODO 1: A stake cannot exceed the current capital or the amount
    # needed to reach GOAL. Return all legal stakes, including the largest.
    return list(range(1, min(capital, GOAL - capital) + 1))


def action_value(capital, stake, values, p_heads):
    """Return the expected value after one toss with this stake."""
    # TODO 2: On heads, add the stake to capital. On tails, subtract it.
    # The terminal values already encode success and ruin.
    return p_heads * values[capital + stake] + (1 - p_heads) * values[capital - stake]


def value_iteration(p_heads, theta):
    values = np.zeros(GOAL + 1)
    values[GOAL] = 1.0
    snapshots = {}
    sweep = 0

    while True:
        sweep += 1
        new_values = values.copy()
        for capital in CAPITALS:
            # TODO 3: Use legal_stakes and action_value to update this
            # capital. Read from values so all updates are simultaneous.
            stakes = legal_stakes(capital)
            if stakes:
                action_values = [action_value(capital, stake, values, p_heads) for stake in stakes]
                new_values[capital] = max(action_values)

        delta = np.max(np.abs(new_values - values))
        values = new_values
        if sweep in (1, 2, 3, 5, 1000):
            snapshots[sweep] = values.copy()
        if delta < theta:
            return values, snapshots, sweep


def greedy_policy(values, p_heads):
    """Return the chosen stake for each nonterminal capital."""
    policy = np.zeros(GOAL + 1, dtype=int)
    for capital in CAPITALS:
        # TODO 4: Choose the smallest stake whose score is within
        # TIE_ATOL of the highest score. Use an absolute score difference.
        # Keep TIE_ATOL fixed across runs so you can compare the policies.
        stakes = legal_stakes(capital)
        if stakes:
            action_values = [action_value(capital, stake, values, p_heads) for stake in stakes]
            max_value = max(action_values)
            for stake, value in zip(stakes, action_values):
                if abs(value - max_value) <= TIE_ATOL:
                    policy[capital] = stake
                    break

    return policy


def compare_tolerances(p_heads):
    runs = {}
    for theta in THETAS:
        values, snapshots, sweeps = value_iteration(p_heads, theta)
        policy = greedy_policy(values, p_heads)
        runs[theta] = values, snapshots, sweeps, policy

    reference_values, _, _, reference_policy = runs[THETAS[-1]]
    print(f"p_heads = {p_heads:g}")
    for theta, (values, _, sweeps, policy) in runs.items():
        value_difference = np.max(np.abs(values - reference_values))
        changed = np.count_nonzero(policy[1:GOAL] != reference_policy[1:GOAL])

        # Score the chosen stakes using a common, tighter value estimate.
        # This helps distinguish changes between near-ties from weaker choices.
        max_gap = max(
            max(action_value(s, a, reference_values, p_heads)
                for a in legal_stakes(s))
            - action_value(s, policy[s], reference_values, p_heads)
            for s in CAPITALS
        )
        print(
            f"  theta={theta:g}  sweeps={sweeps:4d}  "
            f"max value difference={value_difference:.2e}  "
            f"changed stakes={changed:2d}  max action gap={max_gap:.2e}"
        )
    return runs


def plot_results(results):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for col, (p_heads, runs) in enumerate(results.items()):
        value_ax, policy_ax = axes[:, col]
        values, snapshots, _, _ = runs[THETAS[-1]]

        for sweep, snapshot in snapshots.items():
            value_ax.plot(snapshot, alpha=0.55, lw=1, label=f"Sweep {sweep}")
        value_ax.plot(values, color="black", lw=2, label="Final")
        value_ax.set(title=f"p(heads) = {p_heads:g}", ylim=(0, 1.02))
        value_ax.legend(fontsize=8)

        for theta, (_, _, _, policy) in runs.items():
            policy_ax.step(CAPITALS, policy[1:GOAL], where="mid", lw=1.3,
                           alpha=0.75, label=f"θ = {theta:g}")
        policy_ax.legend(fontsize=8)
        value_ax.set(ylabel="Probability of reaching 100", xlim=(0, GOAL))
        policy_ax.set(xlabel="Capital", ylabel="Stake", xlim=(0, GOAL))

    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", metavar="PATH", help="Save the figure to PATH")
    args = parser.parse_args()

    results = {p_heads: compare_tolerances(p_heads) for p_heads in HEAD_PROBS}
    fig = plot_results(results)
    if args.save:
        fig.savefig(args.save, dpi=180)
    else:
        plt.show()


if __name__ == "__main__":
    main()
