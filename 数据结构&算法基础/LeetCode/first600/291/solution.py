class Solution:
    def wordPatternMatch(self, pattern, s):
        assigned = {}
        used = set()

        def match(i, j):
            if i == len(pattern):
                return j == len(s)
            if len(s) - j < len(pattern) - i:
                return False
            c = pattern[i]
            if c in assigned:
                v = assigned[c]
                return s.startswith(v, j) and match(i + 1, j + len(v))
            times = pattern.count(c, i)
            budget = (
                len(s)
                - j
                - sum(
                    len(assigned[d]) if d in assigned else 1
                    for d in pattern[i:]
                    if d != c
                )
            )
            for size in range(1, budget // times + 1):
                part = s[j : j + size]
                if part in used:
                    continue
                assigned[c] = part
                used.add(part)
                if match(i + 1, j + size):
                    return True
                used.remove(part)
                del assigned[c]
            return False

        return match(0, 0)
