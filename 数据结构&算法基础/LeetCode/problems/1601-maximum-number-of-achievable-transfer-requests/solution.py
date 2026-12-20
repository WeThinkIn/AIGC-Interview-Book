from itertools import combinations


class Solution:
    def maximumRequests(self, n, requests):
        fixed = sum(a == b for a, b in requests)
        move = [(1 << (5 * a)) - (1 << (5 * b)) for a, b in requests if a != b]

        def half(data):
            best = {0: 0}
            for k in range(1, len(data) + 1):
                for group in combinations(data, k):
                    best[sum(group)] = k
            return best

        m = len(move) // 2
        a, b = half(move[:m]), half(move[m:])
        return fixed + max(x + b[-v] for v, x in a.items() if -v in b)
