class Solution:
    def countGoodTriplets(self, arr, a, b, c):
        freq = [0] * 1001
        ans = 0
        for j, y in enumerate(arr):
            for k in range(j + 1, len(arr)):
                z = arr[k]
                if abs(y - z) > b:
                    continue
                l = max(0, y - a, z - c)
                r = min(1000, y + a, z + c)
                if l <= r:
                    ans += freq[r] - (freq[l - 1] if l else 0)
            for x in range(y, 1001):
                freq[x] += 1
        return ans
