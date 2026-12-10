"""New reference policies for benchmarking; not part of the original notebooks."""
from collections import deque
import numpy as np


def random_policy(seed=0):
    rng = np.random.default_rng(seed)
    return lambda obs, env: int(rng.integers(env.n_actions))


def _shortest_path(env, target):
    queue = deque([(env.agent_loc, 0, 0)])
    seen = {env.agent_loc}
    while queue:
        loc, first, dist = queue.popleft()
        if loc == target:
            return dist, first
        for action, (dv, dh) in env.moves.items():
            nxt = loc[0] + dv, loc[1] + dh
            if nxt in env.eligible_cells and nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, action if dist == 0 else first, dist + 1))
    return float("inf"), 0


def greedy_policy(obs, env):
    """Deliver existing load; otherwise pursue nearest item that can still be collected."""
    if env.agent_load:
        return _shortest_path(env, env.target_loc)[1]
    options = []
    for loc, age in zip(env.item_locs, env.item_times):
        dist, action = _shortest_path(env, loc)
        if age + max(0, dist - 1) < env.max_response_time:
            options.append((dist, action))
    return min(options)[1] if options else 0
