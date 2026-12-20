class Solution:
    def numOfSubarrays(self, arr, k, threshold):
        limit = k * threshold
        s = sum(arr[i] for i in range(k))
        ans = int(s >= limit)
        for i in range(k, len(arr)):
            s += arr[i] - arr[i - k]
            ans += s >= limit
        return ans
