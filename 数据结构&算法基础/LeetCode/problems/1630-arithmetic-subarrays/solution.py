class Solution:
    def checkArithmeticSubarrays(self, nums, l, r):
        def valid(a, b):
            row = nums[a : b + 1]
            low, high = min(row), max(row)
            if low == high:
                return True
            gap, rem = divmod(high - low, b - a)
            return (
                not rem
                and len(set(row)) == len(row)
                and all((x - low) % gap == 0 for x in row)
            )

        return [valid(a, b) for a, b in zip(l, r)]
