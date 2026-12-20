class Solution:
    def strobogrammaticInRange(self, low, high):
        mirror = {"0": "0", "1": "1", "6": "9", "8": "8", "9": "6"}

        def rank(s, include):
            n = len(s)
            total = 0
            for width in range(1, n):
                total += (
                    3
                    if width == 1
                    else 4 * 5 ** (width // 2 - 1) * (3 if width % 2 else 1)
                )
            half = (n + 1) // 2
            choices = [
                "018" if i == n - 1 - i else "1689" if i == 0 else "01689"
                for i in range(half)
            ]
            tail = 1
            for opts in choices:
                tail *= len(opts)
            for i, opts in enumerate(choices):
                tail //= len(opts)
                total += sum(c < s[i] for c in opts) * tail
                if s[i] not in opts:
                    return total
            v = s[:half] + "".join(mirror[c] for c in reversed(s[: n // 2]))
            return total + int(v < s or (include and v == s))

        return rank(high, True) - rank(low, False)
