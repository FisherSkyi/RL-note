"""Sutton & Barto Example 5.1: first-visit Monte Carlo in blackjack.

Run: python blackjack_monte_carlo.py --episodes 100000 --seed 42
Optional: --plot blackjack_values.png (requires NumPy and Matplotlib).
"""

import argparse
import random
from collections import defaultdict

# Ace is 1 here. The four 10s represent 10, jack, queen, and king.
DECK = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10)


def hand_value(cards):
    """Return the best total and whether an ace is counted as 11."""
    total = sum(cards)
    usable_ace = 1 in cards and total + 10 <= 21
    return total + 10 * usable_ace, usable_ace


def player_action(total):
    """The fixed policy we are evaluating."""
    return "stick" if total >= 20 else "hit"


def play_hand(rng):
    """Return the player's (state, action) trajectory and terminal reward."""
    player = [rng.choice(DECK), rng.choice(DECK)]
    dealer = [rng.choice(DECK), rng.choice(DECK)]
    dealer_showing = dealer[0]
    trajectory = []

    total, usable_ace = hand_value(player)
    if total == 21:
        # A natural ends the hand before the player makes a decision.
        dealer_total, _ = hand_value(dealer)
        return trajectory, 0 if dealer_total == 21 else 1

    # Totals below 12 are forced hits in the book's state representation.
    while total < 12:
        player.append(rng.choice(DECK))
        total, usable_ace = hand_value(player)

    while total <= 21:
        state = (total, dealer_showing, usable_ace)
        action = player_action(total)
        trajectory.append((state, action))
        if action == "stick":
            break
        player.append(rng.choice(DECK))
        total, usable_ace = hand_value(player)

    if total > 21:
        return trajectory, -1

    # Once the player sticks, the environment plays the dealer's hand.
    dealer_total, _ = hand_value(dealer)
    while dealer_total < 17:
        dealer.append(rng.choice(DECK))
        dealer_total, _ = hand_value(dealer)

    if dealer_total > 21 or total > dealer_total:
        return trajectory, 1
    if total < dealer_total:
        return trajectory, -1
    return trajectory, 0


def first_visit_mc(rng, episodes):
    """Estimate v_pi by averaging the return after the first visit per hand."""
    return_sums = defaultdict(float)
    visit_counts = defaultdict(int)

    for _ in range(episodes):
        trajectory, reward = play_hand(rng)
        seen = set()
        for state, _ in trajectory:
            if state in seen:
                continue
            seen.add(state)
            # Every visit has the same return: the terminal reward, with gamma=1.
            return_sums[state] += reward
            visit_counts[state] += 1

    values = {state: total / visit_counts[state] for state, total in return_sums.items()}
    return values, visit_counts


def plot_state_values(seed, output_path, episodes):
    """Plot both ace categories at the sample sizes used in Figure 5.1."""
    import matplotlib.pyplot as plt
    import numpy as np

    # sample_sizes = (1_000, 5_000)
    sample_sizes = (max(1, episodes // 10), episodes)
    # Restart the RNG so the 10,000 hands are a prefix of the larger run.
    estimates = [
        first_visit_mc(random.Random(seed), count)[0] for count in sample_sizes
    ]
    dealer_cards = range(1, 11)
    totals = range(12, 22)
    dealer_grid, total_grid = np.meshgrid(dealer_cards, totals)

    fig, axes = plt.subplots(
        2, 2, figsize=(10, 8),
        subplot_kw={"projection": "3d"},
    )
    fig.suptitle("Blackjack | First-visit Monte Carlo", fontsize=17)
    fig.subplots_adjust(left=0.04, right=0.94, bottom=0.06, top=0.90, hspace=0.20, wspace=0.23)
    for row, usable_ace in enumerate((True, False)):
        for col, (count, values) in enumerate(zip(sample_sizes, estimates)):
            ax = axes[row, col]
            grid = np.array([
                [values.get((total, dealer, usable_ace), np.nan)
                 for dealer in dealer_cards]
                for total in totals
            ])
            ax.plot_surface(
                dealer_grid, total_grid, grid, cmap="coolwarm",
                vmin=-1, vmax=1, edgecolor="#3c4b60", linewidth=0.2,
            )
            ace_label = "Usable ace" if usable_ace else "No usable ace"
            ax.set_title(f"{ace_label} · {count:,} hands", pad=6)
            ax.set(
                xlabel="Dealer's visible card", ylabel="Player total",
                zlabel="Estimated value", xlim=(1, 10), ylim=(12, 21),
                zlim=(-1, 1), xticks=[1, 4, 7, 10],
                yticks=[12, 15, 18, 21], zticks=[-1, 0, 1],
            )
            ax.set_xticklabels(["A", "4", "7", "10"])
            ax.view_init(elev=28, azim=-57)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=10000000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot", metavar="PATH", help="Save the four value plots")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")

    rng = random.Random(args.seed)
    trajectory, reward = play_hand(rng)
    print("Sample hand (player total, dealer's visible card, usable ace)")
    for state, action in trajectory:
        print(f"  {state} -> {action}")
    if not trajectory:
        print("  Natural blackjack. No player decision.")
    print(f"  Terminal reward = {reward:+d}")

    values, counts = first_visit_mc(rng, args.episodes)
    print(f"\nEstimated {len(values)} of 200 state values after {args.episodes:,} hands")
    for state in [(16, 6, False), (20, 6, False), (18, 6, True)]:
        if state in values:
            print(f"  V{state} = {values[state]:+.3f} ({counts[state]:,} visits)")
        else:
            print(f"  V{state} has no samples yet")


    if args.plot:
        plot_state_values(args.seed, args.plot, args.episodes)
        print(f"\nSaved plot to {args.plot}")


if __name__ == "__main__":
    main()
