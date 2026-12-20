class Solution:
    def countPairs(self, nums: list[int], d: int) -> int:
        def digit_sum(x):
            total = 0
            while x:
                x, digit = divmod(x, 10)
                total += digit
            return total

        if d >= len(nums):
            return 0
        eligible = [0] * 82
        sums = bytearray(map(digit_sum, nums))
        result = 0
        for j in range(d, len(nums)):
            eligible[sums[j - d]] += 1
            result += eligible[sums[j]]
        return result
