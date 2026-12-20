from functools import lru_cache


class Solution:
    def nextBeautifulNumber(self, n):
        @lru_cache(None)
        def generate(remaining, start):
            if not remaining:
                return [()]
            result = []
            for d in range(start, remaining + 1):
                for tail in generate(remaining - d, d + 1):
                    result.append((d,) * d + tail)
            return result

        target = str(n)
        for length in range(len(target), 8):
            best = None
            for digits in generate(length, 1):
                if length > len(target):
                    candidate = "".join(map(str, digits))
                else:
                    avail = list(digits)
                    prefix = ""
                    candidate = None
                    for c in target:
                        x = int(c)
                        j = next((i for i, y in enumerate(avail) if y > x), -1)
                        if j >= 0:
                            candidate = (
                                prefix
                                + str(avail[j])
                                + "".join(map(str, avail[:j] + avail[j + 1 :]))
                            )
                        if x not in avail:
                            break
                        avail.remove(x)
                        prefix += c
                if candidate and (best is None or candidate < best):
                    best = candidate
            if best:
                return int(best)
