class Solution:
    def maxWeight(self, edges: list[list[int]], value: list[int]) -> int:
        n = len(value)
        degree = [0] * n
        for a, b in edges:
            degree[a] += 1
            degree[b] += 1
        higher = [set() for _ in value]
        for a, b in edges:
            if (degree[a], a) > (degree[b], b):
                a, b = b, a
            higher[a].add(b)
        options = [[] for _ in value]
        for a, neighbors in enumerate(higher):
            for b in neighbors:
                for c in neighbors & higher[b]:
                    options[a].append((value[b] + value[c], b, c))
                    options[b].append((value[a] + value[c], a, c))
                    options[c].append((value[a] + value[b], a, b))
        answer = 0
        for main, pairs in enumerate(options):
            if not pairs:
                continue
            short = set()

            def select(ban):
                candidate = max(
                    (
                        edge
                        for edge in pairs
                        if edge[1] not in ban and edge[2] not in ban
                    ),
                    default=None,
                )
                if candidate is None:
                    return
                short.add(candidate)
                if len(ban) < 2:
                    select(ban | {candidate[1]})
                    select(ban | {candidate[2]})

            select(set())
            for total, u, v in pairs:
                for _, a, b in short:
                    score = total + value[main]
                    if a != u and a != v:
                        score += value[a]
                    if b != u and b != v:
                        score += value[b]
                    if score > answer:
                        answer = score
        return answer
