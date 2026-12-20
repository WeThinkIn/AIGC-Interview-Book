class Solution:
    def maxProduct(self, s):
        n = len(s)
        full = (1 << n) - 1
        best = [0] * (full + 1)
        for mask in range(1, full + 1):
            first = mask & -mask
            last = 1 << (mask.bit_length() - 1)
            if first == last:
                best[mask] = 1
            elif s[first.bit_length() - 1] == s[last.bit_length() - 1]:
                best[mask] = 2 + best[mask ^ first ^ last]
            else:
                best[mask] = max(best[mask ^ first], best[mask ^ last])
        return max(best[m] * best[full ^ m] for m in range(1 << n - 1))
