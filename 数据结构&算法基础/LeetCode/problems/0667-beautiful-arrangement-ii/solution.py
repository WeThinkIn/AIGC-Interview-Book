class Solution:
    def constructArray(self, n, k):
        out = []
        i, j = 1, k + 1
        while i <= j:
            out.append(i)
            if i < j:
                out.append(j)
            i += 1
            j -= 1
        out.extend(range(k + 2, n + 1))
        return out
