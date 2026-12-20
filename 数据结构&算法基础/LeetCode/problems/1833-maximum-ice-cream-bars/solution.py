from collections import Counter


class Solution:
    def maxIceCream(self, costs, coins):
        freq = Counter(costs)
        ans = 0
        for p in sorted(freq):
            take = min(coins // p, freq[p])
            ans += take
            coins -= p * take
            if coins < p:
                break
        return ans
