class Solution:
    def maxArea(self, h, w, horizontalCuts, verticalCuts):
        def gap(length, cuts):
            cuts.sort()
            ans = prev = 0
            for x in cuts:
                ans = max(ans, x - prev)
                prev = x
            return max(ans, length - prev)

        return gap(h, horizontalCuts) * gap(w, verticalCuts) % 1000000007
