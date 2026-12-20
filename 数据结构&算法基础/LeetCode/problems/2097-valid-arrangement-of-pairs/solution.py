from collections import defaultdict


class Solution:
    def validArrangement(self, pairs):
        out = defaultdict(list)
        gap = defaultdict(int)
        for x, y in pairs:
            out[x].append(y)
            gap[x] += 1
            gap[y] -= 1
        start = next((x for x, d in gap.items() if d == 1), pairs[0][0])
        stack = [start]
        route = []
        while stack:
            x = stack[-1]
            if out[x]:
                stack.append(out[x].pop())
            else:
                route.append(stack.pop())
        return [[route[i], route[i - 1]] for i in range(len(route) - 1, 0, -1)]
