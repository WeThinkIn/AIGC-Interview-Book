"""Counting, constrained shortest paths, and exact integer assignment."""

from collections import defaultdict
from heapq import heappop, heappush


def count_divisible_pairs(values, k: int) -> int:
    if type(k) is not int or k <= 0:
        raise ValueError("k must be a positive integer")
    counts = defaultdict(int)
    result = 0
    for value in values:
        remainder = value % k
        result += counts.get((-remainder) % k, 0)
        counts[remainder] += 1
    return result


def shortest_magic_path(n, ordinary_edges, magic_edges, k, start, target):
    """Directed nonnegative graph, <= k magic edges, no consecutive magic edges.

    Return None if unreachable. An ordinary zero-cost edge still resets the
    consecutive-magic flag. Self-loops and parallel edges retain their meaning.
    """
    if type(n) is not int or n <= 0 or type(k) is not int or k < 0:
        raise ValueError("n must be positive and k nonnegative")

    def check_vertex(vertex):
        if type(vertex) is not int or not 0 <= vertex < n:
            raise ValueError("vertex out of range")

    check_vertex(start)
    check_vertex(target)
    ordinary = [[] for _ in range(n)]
    magic = [[] for _ in range(n)]
    for u, v, weight in ordinary_edges:
        check_vertex(u)
        check_vertex(v)
        if type(weight) is not int or weight < 0:
            raise ValueError("ordinary costs must be nonnegative integers")
        ordinary[u].append((v, weight))
    for u, v in magic_edges:
        check_vertex(u)
        check_vertex(v)
        magic[u].append(v)
    distances = {(start, 0, False): 0}
    heap = [(0, start, 0, False)]
    while heap:
        distance, vertex, used, last = heappop(heap)
        if distances[(vertex, used, last)] != distance:
            continue
        if vertex == target:
            return distance
        candidates = [((v, used, False), distance + cost) for v, cost in ordinary[vertex]]
        if used < k and not last:
            candidates.extend(((v, used + 1, True), distance) for v in magic[vertex])
        for state, candidate in candidates:
            known = distances.get(state)
            if known is None or candidate < known:
                distances[state] = candidate
                heappush(heap, (candidate, *state))
    return None


def max_weight_assignment(weights):
    """Maximum-weight perfect matching of a complete integer square matrix.

    Hungarian primal-dual algorithm, O(n**3) arithmetic operations.
    None denotes uninitialized slack so arbitrary-size integers never meet
    an invented finite infinity or undergo a float conversion.
    """
    n = len(weights)
    if any(len(row) != n for row in weights):
        raise ValueError("weights must be square")
    if any(type(value) is not int for row in weights for value in row):
        raise ValueError("weights must be integers")
    u, v = [0] * (n + 1), [0] * (n + 1)
    matched, previous = [0] * (n + 1), [0] * (n + 1)
    for row_to_add in range(1, n + 1):
        matched[0] = row_to_add
        slack = [None] * (n + 1)
        used = [False] * (n + 1)
        column = 0
        while True:
            used[column] = True
            row = matched[column]
            delta, following = None, None
            for candidate in range(1, n + 1):
                if used[candidate]:
                    continue
                reduced = -weights[row - 1][candidate - 1] - u[row] - v[candidate]
                if slack[candidate] is None or reduced < slack[candidate]:
                    slack[candidate] = reduced
                    previous[candidate] = column
                if delta is None or slack[candidate] < delta:
                    delta, following = slack[candidate], candidate
            assert delta is not None and following is not None
            for candidate in range(n + 1):
                if used[candidate]:
                    u[matched[candidate]] += delta
                    v[candidate] -= delta
                elif slack[candidate] is not None:
                    slack[candidate] -= delta
            column = following
            if matched[column] == 0:
                break
        while column:
            before = previous[column]
            matched[column] = matched[before]
            column = before
    assignment = [-1] * n
    for right in range(1, n + 1):
        assignment[matched[right] - 1] = right - 1
    return sum(weights[left][right] for left, right in enumerate(assignment)), assignment
