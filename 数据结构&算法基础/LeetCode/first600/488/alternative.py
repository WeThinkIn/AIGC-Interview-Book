from functools import lru_cache


class Solution:
    def findMinStep(self, board, hand):
        def insert(s, i, c):
            if i and s[i - 1] == c:
                return None
            if s[i] != c:
                if not i or s[i] != s[i - 1]:
                    return None
                return s[:i] + c + s[i:]
            if i + 1 == len(s) or s[i + 1] != c:
                return s[:i] + c + s[i:]
            left, right = i, i + 2
            while left and right < len(s) and s[left - 1] == s[right]:
                ch = s[right]
                a, b = left - 1, right + 1
                while a and s[a - 1] == ch:
                    a -= 1
                while b < len(s) and s[b] == ch:
                    b += 1
                if left - a + b - right < 3:
                    break
                left, right = a, b
            return s[:left] + s[right:]

        @lru_cache(None)
        def solve(s, bag):
            if not s:
                return 0
            if not bag:
                return 6
            need = 0
            for c in set(s):
                missing = 3 - s.count(c)
                if missing > 0:
                    if bag.count(c) < missing:
                        return 6
                    need += missing
            best = 6
            for j, c in enumerate(bag):
                if j and c == bag[j - 1]:
                    continue
                rest = bag[:j] + bag[j + 1 :]
                for i in range(len(s)):
                    after = insert(s, i, c)
                    if after is None:
                        continue
                    best = min(best, 1 + solve(after, rest))
                    if best == need:
                        return best
            return best

        ans = solve(board, "".join(sorted(hand)))
        return ans if ans <= len(hand) else -1
