class Solution:
    def minAbsDifference(self, nums, goal):
        def sums(a):
            s = {0}
            for x in a:
                s.update([x + y for y in s])
            return sorted(s)

        h = len(nums) // 2
        a, b = sums(nums[:h]), sums(nums[h:])
        i, j = 0, len(b) - 1
        best = abs(goal)
        while i < len(a) and j >= 0:
            delta = a[i] + b[j] - goal
            if not delta:
                return 0
            best = min(best, abs(delta))
            if delta < 0:
                i += 1
            else:
                j -= 1
        return best
