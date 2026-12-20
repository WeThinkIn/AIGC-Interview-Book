class Solution:
    def maximumSegmentSum(self, nums, removeQueries):
        n = len(nums)
        sums = [0] * n
        length = [0] * n
        ans = [0] * n
        best = 0
        for i in range(n - 1, -1, -1):
            ans[i] = best
            x = removeQueries[i]
            l = length[x - 1] if x else 0
            r = length[x + 1] if x + 1 < n else 0
            total = nums[x]
            if l:
                total += sums[x - 1]
            if r:
                total += sums[x + 1]
            start, end = x - l, x + r
            length[start] = length[end] = l + r + 1
            sums[start] = sums[end] = total
            if total > best:
                best = total
        return ans
