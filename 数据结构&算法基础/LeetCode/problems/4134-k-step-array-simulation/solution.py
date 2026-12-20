class Solution:
    def simulateArray(self, nums: list[int], k: int) -> list[int]:
        a = nums.copy()
        for _ in range(k):
            previous = a[0]
            for i, current in enumerate(a):
                increase = i > 0 and current > previous
                decrease = i + 1 < len(a) and current <= a[i + 1]
                a[i] = current + increase - decrease
                previous = current
        return a
