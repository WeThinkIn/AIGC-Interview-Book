from bisect import bisect_left, bisect_right


class Solution:
    def findNumberOfLIS(self, nums):
        tails = []
        ends = []
        counts = []
        for x in nums:
            i = bisect_left(tails, x)
            ways = 1
            if i:
                row = ends[i - 1]
                j = bisect_right(row, -x)
                ways = counts[i - 1][-1] - counts[i - 1][j]
            if i == len(tails):
                tails.append(x)
                ends.append([])
                counts.append([0])
            else:
                tails[i] = x
            ends[i].append(-x)
            counts[i].append(counts[i][-1] + ways)
        return counts[-1][-1]
