class Solution:
    def countTriplets(self, arr):
        count = {0: 1}
        positions = {0: 0}
        x = ans = 0
        for end, v in enumerate(arr, 1):
            x ^= v
            seen = count.get(x, 0)
            ans += seen * (end - 1) - positions.get(x, 0)
            count[x] = seen + 1
            positions[x] = positions.get(x, 0) + end
        return ans
