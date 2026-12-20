class Solution:
    def numberOfCombinations(self, num):
        if num[0] == "0":
            return 0
        mod = 1000000007
        n = len(num)
        prev = [1] + [0] * n
        for width in range(1, n + 1):
            cur = prev.copy()
            diff = 0
            for i in range(n - width + 1):
                if num[i] == "0":
                    continue
                count = prev[i]
                if i >= width:
                    start = i - width
                    if diff < start:
                        diff = start
                    while diff < i and num[diff] == num[diff + width]:
                        diff += 1
                    if diff >= i or num[diff] < num[diff + width]:
                        count = cur[i]
                val = cur[i + width] + count
                cur[i + width] = val - mod if val >= mod else val
            prev = cur
        return prev[n]
