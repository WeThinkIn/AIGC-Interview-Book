class Solution:
    def orderlyQueue(self, s, k):
        if k > 1:
            return "".join(sorted(s))
        n = len(s)
        a = s + s
        i, j, d = 0, 1, 0
        while i < n and j < n and d < n:
            if a[i + d] == a[j + d]:
                d += 1
                continue
            if a[i + d] > a[j + d]:
                i += d + 1
                if i <= j:
                    i = j + 1
            else:
                j += d + 1
                if j <= i:
                    j = i + 1
            d = 0
        start = min(i, j)
        return a[start : start + n]
