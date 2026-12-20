from heapq import nsmallest


class Solution:
    def kWeakestRows(self, mat, k):
        def size(i):
            row = mat[i]
            lo, hi = 0, len(row)
            while lo < hi:
                mid = (lo + hi) // 2
                if row[mid]:
                    lo = mid + 1
                else:
                    hi = mid
            return lo, i

        return nsmallest(k, range(len(mat)), key=size)
