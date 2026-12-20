class Solution:
    def lengthOfLongestSubstringTwoDistinct(self, s):
        left = tail = best = 0
        last = other = None
        for i, c in enumerate(s):
            if c != last:
                if c != other:
                    left = tail
                tail = i
                other, last = last, c
            best = max(best, i - left + 1)
        return best
