class Solution:
    def longestConsecutive(self, nums: list[int]) -> int:
        size = {}
        best = 0
        get = size.get
        for x in nums:
            if x in size:
                continue
            a, b = get(x - 1, 0), get(x + 1, 0)
            length = a + b + 1
            size[x] = size[x - a] = size[x + b] = length
            if length > best:
                best = length
        return best
