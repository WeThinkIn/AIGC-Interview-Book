class Solution:
    def lengthOfLongestSubstringKDistinct(self, s, k):
        count = {}
        left = best = 0
        for right, c in enumerate(s):
            count[c] = count.get(c, 0) + 1
            while len(count) > k:
                x = s[left]
                count[x] -= 1
                if not count[x]:
                    del count[x]
                left += 1
            best = max(best, right - left + 1)
        return best
