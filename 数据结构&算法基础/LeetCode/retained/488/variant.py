from functools import cache


class Solution:
    def findMinStep(self, board, hand):
        bad = len(hand) + 1

        @cache
        def solve(s, h):
            if not s:
                return 0
            if not h:
                return bad
            lower = 0
            for c in set(s):
                missing = 3 - s.count(c)
                if missing > 0:
                    if h.count(c) < missing:
                        return bad
                    lower += missing
            best = bad
            choices = []
            for c in set(h):
                rest = h.replace(c, "", 1)
                for i, v in enumerate(s):
                    if i and s[i - 1] == c:
                        continue
                    if v == c and i + 1 < len(s) and s[i + 1] == c:
                        a, b = i, i + 2
                        while a and b < len(s) and s[a - 1] == s[b]:
                            x, y = a - 1, b + 1
                            if x and s[x - 1] == s[b]:
                                x -= 1
                            if y < len(s) and s[y] == s[b]:
                                y += 1
                            if (a - x) + (y - b) < 3:
                                break
                            a, b = x, y
                        t = s[:a] + s[b:]
                        best = min(best, 1 + solve(min(t, t[::-1]), rest))
                        if best == max(lower, 1):
                            return best
                    elif v == c or (i and s[i - 1] == v):
                        choices.append((s[:i] + c + s[i:], rest))
            if best <= 2:
                return best
            for t, rest in choices:
                best = min(best, 1 + solve(min(t, t[::-1]), rest))
                if best == max(2, lower):
                    break
            return best

        result = solve(board, "".join(sorted(hand)))
        return result if result < bad else -1
