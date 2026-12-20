from functools import lru_cache
import re


class Solution:
    def findMinStep(self, board, hand):
        pattern = re.compile(r"(.)\1{2,}")

        def shrink(text):
            while True:
                short = pattern.sub("", text)
                if short == text:
                    return text
                text = short

        @lru_cache(None)
        def solve(text, bag):
            if not text:
                return 0
            if not bag or any(text.count(c) + bag.count(c) < 3 for c in set(text)):
                return 6
            best = 6
            for j, c in enumerate(bag):
                if j and c == bag[j - 1]:
                    continue
                rest = bag[:j] + bag[j + 1 :]
                for i, ch in enumerate(text):
                    if i and text[i - 1] == c:
                        continue
                    if ch == c or (i and text[i - 1] == ch):
                        after = shrink(text[:i] + c + text[i:])
                        best = min(best, 1 + solve(after, rest))
            return best

        ans = solve(board, "".join(sorted(hand)))
        return ans if ans <= len(hand) else -1
