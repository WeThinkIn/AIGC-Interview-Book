from collections import Counter


class Solution:
    def numTriplets(self, nums1, nums2):
        a, b = Counter(nums1), Counter(nums2)

        def solve(first, second):
            total = 0
            for x, f in first.items():
                square = x * x
                for y, g in second.items():
                    if y > x:
                        continue
                    z, r = divmod(square, y)
                    if r:
                        continue
                    if y == z:
                        total += f * g * (g - 1) // 2
                    else:
                        total += f * g * second[z]
            return total

        return solve(a, b) + solve(b, a)
