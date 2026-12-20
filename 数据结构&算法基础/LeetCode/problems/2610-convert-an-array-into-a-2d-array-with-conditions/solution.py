from collections import Counter


class Solution:
    def findMatrix(self, nums):
        seen = Counter()
        rows = []
        for x in nums:
            i = seen[x]
            if i == len(rows):
                rows.append([])
            rows[i].append(x)
            seen[x] += 1
        return rows
