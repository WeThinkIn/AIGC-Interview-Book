from collections import Counter


class Solution:
    def minimumOperations(self, nums):
        even = Counter(nums[::2]).most_common(2)
        odd = Counter(nums[1::2]).most_common(2)
        even.append((None, 0))
        odd.append((None, 0))
        return len(nums) - max(a + b for x, a in even for y, b in odd if x != y)
