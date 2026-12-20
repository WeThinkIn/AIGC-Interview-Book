class Solution:
    def findSubsequences(self, nums):
        out = []
        path = []

        def visit(start):
            if len(path) >= 2:
                out.append(path[:])
            used = set()
            for i in range(start, len(nums)):
                x = nums[i]
                if x in used or (path and x < path[-1]):
                    continue
                used.add(x)
                path.append(x)
                visit(i + 1)
                path.pop()

        visit(0)
        return out
