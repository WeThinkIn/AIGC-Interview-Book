class Solution:
    def maxSatisfaction(self, satisfaction):
        running = ans = 0
        for value in sorted(satisfaction, reverse=True):
            running += value
            if running <= 0:
                break
            ans += running
        return ans
