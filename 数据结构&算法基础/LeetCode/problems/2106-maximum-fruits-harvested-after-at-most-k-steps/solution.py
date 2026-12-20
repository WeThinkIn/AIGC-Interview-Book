class Solution:
    def maxTotalFruits(self, fruits, startPos, k):
        left = total = best = 0
        for right, (x, v) in enumerate(fruits):
            total += v
            while left <= right:
                a = fruits[left][0]
                if x - a + min(abs(startPos - a), abs(startPos - x)) <= k:
                    break
                total -= fruits[left][1]
                left += 1
            best = max(best, total)
        return best
