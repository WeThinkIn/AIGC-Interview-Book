class Solution:
    def canArrange(self, arr, k):
        freq = [0] * k
        for x in arr:
            freq[x % k] += 1
        if freq[0] % 2:
            return False
        if k % 2 == 0 and freq[k // 2] % 2:
            return False
        return all(freq[i] == freq[k - i] for i in range(1, (k + 1) // 2))
