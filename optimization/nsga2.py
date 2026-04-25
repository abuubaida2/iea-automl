"""
C1: Custom NSGA-II multi-objective optimizer implemented from scratch.
Includes non-dominated sorting, crowding distance, tournament selection,
SBX crossover, and polynomial mutation.

No external optimization libraries (Optuna, DEAP, pymoo) are used.
"""

import numpy as np


# ---------------------------------------------------------------------------
# C1: Non-dominated sorting (Deb's definition)
# ---------------------------------------------------------------------------

def _dominates(a, b):
    """A dominates B if A <= B on all objectives and A < B on at least one."""
    return bool(np.all(a <= b) and np.any(a < b))


def fast_non_dominated_sort(objectives):
    """
    C1: Deb's fast non-dominated sorting.

    Parameters
    ----------
    objectives : np.ndarray, shape (n, m)
        All objectives are minimized.

    Returns
    -------
    list[list[int]]
        Ranked fronts; each front is a list of population indices.
    """
    n = len(objectives)
    domination_count = np.zeros(n, dtype=int)
    dominated_set = [[] for _ in range(n)]
    fronts = [[]]

    for i in range(n):
        for j in range(i + 1, n):
            if _dominates(objectives[i], objectives[j]):
                dominated_set[i].append(j)
                domination_count[j] += 1
            elif _dominates(objectives[j], objectives[i]):
                dominated_set[j].append(i)
                domination_count[i] += 1

    for i in range(n):
        if domination_count[i] == 0:
            fronts[0].append(i)

    k = 0
    while fronts[k]:
        next_front = []
        for i in fronts[k]:
            for j in dominated_set[i]:
                domination_count[j] -= 1
                if domination_count[j] == 0:
                    next_front.append(j)
        k += 1
        if not next_front:
            break
        fronts.append(next_front)

    return [f for f in fronts if f]


# ---------------------------------------------------------------------------
# C1: Crowding distance
# ---------------------------------------------------------------------------

def crowding_distance(front_indices, objectives):
    """
    C1: Per-individual crowding distance within a front.
    Boundary individuals receive distance = infinity.

    Parameters
    ----------
    front_indices : array-like of int
    objectives : np.ndarray, shape (total_pop, m)

    Returns
    -------
    np.ndarray of shape (len(front_indices),)
    """
    front_indices = np.asarray(front_indices)
    n = len(front_indices)
    if n <= 2:
        return np.full(n, np.inf)

    distances = np.zeros(n)
    obj_vals = objectives[front_indices]
    m = obj_vals.shape[1]

    for j in range(m):
        sorted_idx = np.argsort(obj_vals[:, j])
        distances[sorted_idx[0]] = np.inf
        distances[sorted_idx[-1]] = np.inf

        obj_range = obj_vals[sorted_idx[-1], j] - obj_vals[sorted_idx[0], j]
        if obj_range < 1e-14:
            continue

        for k_idx in range(1, n - 1):
            distances[sorted_idx[k_idx]] += (
                obj_vals[sorted_idx[k_idx + 1], j] - obj_vals[sorted_idx[k_idx - 1], j]
            ) / obj_range

    return distances


# ---------------------------------------------------------------------------
# C1: Tournament selection
# ---------------------------------------------------------------------------

def tournament_selection(pop_size, ranks, crowding_dists, rng):
    """
    C1: Binary tournament — prefer lower rank; break ties by higher crowding distance.

    Returns index of the selected individual.
    """
    i, j = rng.randint(0, pop_size, size=2)
    if ranks[i] < ranks[j]:
        return i
    if ranks[j] < ranks[i]:
        return j
    return i if crowding_dists[i] >= crowding_dists[j] else j


# ---------------------------------------------------------------------------
# C1: Simulated Binary Crossover (SBX)
# ---------------------------------------------------------------------------

def sbx_crossover(parent1, parent2, bounds, eta=15.0, rng=None):
    """
    C1: Simulated Binary Crossover. Returns two offspring arrays.
    """
    if rng is None:
        rng = np.random.RandomState()

    child1 = parent1.copy()
    child2 = parent2.copy()

    for i in range(len(parent1)):
        if rng.random() > 0.5:
            continue
        if abs(parent1[i] - parent2[i]) < 1e-14:
            continue

        y1, y2 = min(parent1[i], parent2[i]), max(parent1[i], parent2[i])
        lb, ub = bounds[i]

        beta = 1.0 + (2.0 * (y1 - lb) / max(y2 - y1, 1e-14))
        alpha = 2.0 - beta ** (-(eta + 1.0))
        u = rng.random()
        if u <= 1.0 / alpha:
            betaq = (u * alpha) ** (1.0 / (eta + 1.0))
        else:
            betaq = (1.0 / max(2.0 - u * alpha, 1e-14)) ** (1.0 / (eta + 1.0))

        child1[i] = 0.5 * ((y1 + y2) - betaq * (y2 - y1))
        child2[i] = 0.5 * ((y1 + y2) + betaq * (y2 - y1))

        child1[i] = np.clip(child1[i], lb, ub)
        child2[i] = np.clip(child2[i], lb, ub)

    return child1, child2


# ---------------------------------------------------------------------------
# C1: Polynomial mutation
# ---------------------------------------------------------------------------

def polynomial_mutation(individual, bounds, eta=20.0, pm=None, rng=None):
    """
    C1: Polynomial mutation. pm defaults to 1/n_variables.
    """
    if rng is None:
        rng = np.random.RandomState()

    n = len(individual)
    if pm is None:
        pm = 1.0 / n

    mutant = individual.copy()

    for i in range(n):
        if rng.random() > pm:
            continue

        lb, ub = bounds[i]
        delta_max = ub - lb
        if delta_max < 1e-14:
            continue

        u = rng.random()
        if u < 0.5:
            delta = (2.0 * u) ** (1.0 / (eta + 1.0)) - 1.0
        else:
            delta = 1.0 - (2.0 * (1.0 - u)) ** (1.0 / (eta + 1.0))

        mutant[i] = individual[i] + delta * delta_max
        mutant[i] = np.clip(mutant[i], lb, ub)

    return mutant


# ---------------------------------------------------------------------------
# C1: NSGA-II generation step
# ---------------------------------------------------------------------------

def nsga2_step(pop_configs, pop_objectives, off_configs, off_objectives, pop_size):
    """
    C1: One NSGA-II generation step.
    Combine population + offspring, apply non-dominated sort + crowding distance,
    and select top pop_size individuals.

    Returns (selected_configs, selected_objectives) as numpy arrays.
    """
    combined_configs = np.vstack([pop_configs, off_configs])
    combined_objectives = np.vstack([pop_objectives, off_objectives])
    n = len(combined_configs)

    fronts = fast_non_dominated_sort(combined_objectives)

    selected_indices = []
    for front in fronts:
        if len(selected_indices) + len(front) <= pop_size:
            selected_indices.extend(front)
        else:
            remaining = pop_size - len(selected_indices)
            if remaining <= 0:
                break
            distances = crowding_distance(np.array(front), combined_objectives)
            sorted_by_dist = np.argsort(-distances)  # descending
            selected_indices.extend([front[idx] for idx in sorted_by_dist[:remaining]])
            break

    selected_indices = np.array(selected_indices[:pop_size])
    return combined_configs[selected_indices], combined_objectives[selected_indices]


# ---------------------------------------------------------------------------
# C1: Offspring generation
# ---------------------------------------------------------------------------

def generate_offspring(pop_configs, pop_objectives, bounds, n_offspring=1, rng=None):
    """
    C1: Generate offspring via tournament selection, SBX crossover,
    and polynomial mutation.

    Returns np.ndarray of shape (n_offspring, n_dims).
    """
    if rng is None:
        rng = np.random.RandomState()

    n = len(pop_configs)

    # Compute ranks and crowding distances for tournament selection
    fronts = fast_non_dominated_sort(pop_objectives)
    ranks = np.zeros(n, dtype=int)
    all_distances = np.zeros(n)

    for rank_idx, front in enumerate(fronts):
        for idx in front:
            ranks[idx] = rank_idx
        distances = crowding_distance(np.array(front), pop_objectives)
        for fi, idx in enumerate(front):
            all_distances[idx] = distances[fi]

    offspring = []
    for _ in range(n_offspring):
        p1_idx = tournament_selection(n, ranks, all_distances, rng)
        p2_idx = tournament_selection(n, ranks, all_distances, rng)

        child1, _child2 = sbx_crossover(
            pop_configs[p1_idx], pop_configs[p2_idx], bounds, rng=rng
        )
        child1 = polynomial_mutation(child1, bounds, rng=rng)
        offspring.append(child1)

    return np.array(offspring)
