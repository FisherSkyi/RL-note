"""Sutton & Barto Exercise 4.7. Fill in TODOs 1-5.

Run python jacks_car_rental_starter.py --check-model to check the supplied model.
After completing the TODOs, run without flags for the original problem, and
with --modified for Exercise 4.7. Requires NumPy.
"""

import argparse
import math
import matplotlib.pyplot as plt
import numpy as np

CAPACITY = 20
MAX_MOVE = 5
GAMMA = 0.9
TOL = 1e-6 # stop evaluating the current policy once every state’s value changes by less than \(0.000001\) in one sweep
LOCATIONS = range(CAPACITY + 1)
STATES = [(i, j) for i in LOCATIONS for j in LOCATIONS]


def capped_poisson(rate):
    """Distribution of min(Poisson(rate), CAPACITY)."""
    probabilities = np.array([
        math.exp(-rate) * rate**k / math.factorial(k)
        for k in range(CAPACITY)
    ])
    return np.append(probabilities, 1.0 - probabilities.sum())


def location_model(request_rate, return_rate):
    """Return P[cars, next_cars] and revenue[cars] for one location."""
    requests = capped_poisson(request_rate)
    returns = capped_poisson(return_rate)
    transition = np.zeros((CAPACITY + 1, CAPACITY + 1))
    revenue = np.zeros(CAPACITY + 1)

    for cars in LOCATIONS:
        for demand, demand_prob in enumerate(requests):
            rented = min(cars, demand)
            revenue[cars] += demand_prob * 10 * rented
            for returned, return_prob in enumerate(returns):
                next_cars = min(CAPACITY, cars - rented + returned)
                transition[cars, next_cars] += demand_prob * return_prob
    return transition, revenue


P1, REVENUE1 = location_model(3, 3)
P2, REVENUE2 = location_model(4, 2)


def after_move(state, action):
    """Positive actions move cars from location 1 to location 2."""
    i, j = state
    return i - action, j + action


def feasible_actions(state):
    """Return the legal signed move counts for this state."""
    # TODO 1: Try the integers from -MAX_MOVE to MAX_MOVE. Keep moves
    # that leave both locations between zero and CAPACITY inclusive.
    for action in range(-MAX_MOVE, MAX_MOVE + 1):
        # Check if the action is feasible
        cars1, cars2 = after_move(state, action)
        if 0 <= cars1 <= CAPACITY and 0 <= cars2 <= CAPACITY:
            yield action # yield 


def overnight_cost(action, cars1, cars2, modified):
    """Return the cost of transfers and parking after the move."""
    cost = 2 * abs(action)

    if modified:
        if action > 0:
            cost -= 2  # First car from location 1 to 2 is free.
        if cars1 > 10:
            cost += 4
        if cars2 > 10:
            cost += 4

    return cost


def action_value_slow(state, action, V, modified):
    """Return the Bellman lookahead score for one feasible action."""
    cars1, cars2 = after_move(state, action)
    # TODO 3: Combine expected rental revenue, overnight cost, and the
    # discounted expected next-state value. Use P1[cars1] and P2[cars2].
    # The locations are independent given the post-transfer inventories.
    # What weight should V[next1, next2] receive?

    expected_value = 0.0
    for next_cars1 in LOCATIONS:
        for next_cars2 in LOCATIONS:
            prob1 = P1[cars1, next_cars1]
            prob2 = P2[cars2, next_cars2]
            reward = REVENUE1[cars1] + REVENUE2[cars2]
            cost = overnight_cost(action, cars1, cars2, modified)
            expected_value += prob1 * prob2 * (reward - cost + GAMMA * V[next_cars1, next_cars2])
    return expected_value


def action_value(state, action, V, modified):
    cars1, cars2 = after_move(state, action)

    revenue = REVENUE1[cars1] + REVENUE2[cars2]
    cost = overnight_cost(action, cars1, cars2, modified)

    # Average V over both locations' independent next inventories.
    future_value = P1[cars1] @ V @ P2[cars2]

    return revenue - cost + GAMMA * future_value


def evaluate(policy, V, modified):
    """Evaluate the fixed policy to tolerance; warm-start from V."""
    while True:
        new_V = np.empty_like(V)
        for state in STATES:
            # TODO 4: Fill new_V[state] from the fixed policy action
            # and the previous sweep's V table.
            action = policy[state]
            new_V[state] = action_value(state, action, V, modified)
        if np.max(np.abs(new_V - V)) < TOL:
            return new_V
        V = new_V


def improve(policy, V, modified):
    """Update the policy in place and return True if it is stable."""
    stable = True
    for state in STATES:
        # TODO 5: Score each feasible action using the same V table.
        # Update policy[state] only if the best candidate improves on
        # the current action by more than TOL. Track whether any changed.
        old_action = policy[state]
        old_value = action_value(state, old_action, V, modified)
        best_action = old_action
        best_value = old_value
        for action in feasible_actions(state):
            new_value = action_value(state, action, V, modified)
            if new_value > best_value:
                best_action = action
                best_value = new_value
        if best_value - old_value > TOL:
            policy[state] = best_action
            stable = False
    return stable


def policy_iteration(modified):
    V = np.zeros((CAPACITY + 1, CAPACITY + 1))
    policy = np.zeros_like(V, dtype=int) # start with move 0 cars
    while True:
        V = evaluate(policy, V, modified)
        if improve(policy, V, modified):
            return V, policy


def check_model():
    for transition, revenue in [(P1, REVENUE1), (P2, REVENUE2)]:
        np.testing.assert_allclose(transition.sum(axis=1), 1.0)
        assert (transition >= 0).all()
        assert revenue[0] == 0
    assert after_move((8, 5), 2) == (6, 7)
    print("Supplied model checks passed.")




def plot_results(V, policy, modified):
    fig, (ax_policy, ax_value) = plt.subplots(
        1, 2, figsize=(11, 5), layout="constrained"
    )

    policy_image = ax_policy.imshow(
        policy,
        origin="lower",
        interpolation="nearest",
        cmap="RdBu_r",
        vmin=-MAX_MOVE,
        vmax=MAX_MOVE,
    )
    ax_policy.set_title("Optimal overnight transfer")
    fig.colorbar(
        policy_image,
        ax=ax_policy,
        ticks=range(-MAX_MOVE, MAX_MOVE + 1),
        label="Cars moved (+ from location 1 to 2)",
    )

    value_image = ax_value.imshow(
        V, origin="lower", interpolation="nearest", cmap="viridis"
    )
    ax_value.set_title("State value")
    fig.colorbar(value_image, ax=ax_value, label="Expected discounted profit ($)")

    for ax in (ax_policy, ax_value):
        ax.set_xlabel("Cars at location 2")
        ax.set_ylabel("Cars at location 1")
        ax.set_xticks(range(0, CAPACITY + 1, 5))
        ax.set_yticks(range(0, CAPACITY + 1, 5))

    fig.suptitle("Exercise 4.7" if modified else "Original Jack’s Car Rental")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modified", action="store_true")
    parser.add_argument("--check-model", action="store_true")
    args = parser.parse_args()

    if args.check_model:
        check_model()
        return

    V, policy = policy_iteration(args.modified)
    plot_results(V, policy, args.modified)
    
    residuals = {
        s: abs(V[s] - max(
            action_value(s, a, V, args.modified)
            for a in feasible_actions(s)
        ))
        for s in STATES
    }
    worst_state = max(residuals, key=residuals.get)
    print("Bellman optimality residual:", residuals[worst_state])
    print("Worst state:", worst_state)

    print("Policy (rows: location 1 inventory; columns: location 2 inventory)")
    print(policy)
    # print("Value table")
    # print(np.round(V, 2))

if __name__ == "__main__":
    main()
