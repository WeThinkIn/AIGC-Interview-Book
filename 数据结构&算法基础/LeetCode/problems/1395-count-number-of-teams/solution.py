class Solution:
    def numTeams(self, rating):
        n = len(rating)
        rank = {x: i + 1 for i, x in enumerate(sorted(rating))}
        bit = [0] * (n + 1)
        ans = 0
        for i, x in enumerate(rating):
            j = rank[x]
            smaller = 0
            while j:
                smaller += bit[j]
                j -= j & -j
            j = rank[x]
            greater = i - smaller
            ans += smaller * (n - j - greater) + greater * (j - 1 - smaller)
            while j <= n:
                bit[j] += 1
                j += j & -j
        return ans
