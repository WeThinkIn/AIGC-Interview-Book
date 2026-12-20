from collections import Counter


class Solution:
    def takeCharacters(self, s, k):
        outside = Counter(s)
        if any(outside[c] < k for c in "abc"):
            return -1
        left = longest = 0
        for i, c in enumerate(s):
            outside[c] -= 1
            while outside[c] < k:
                outside[s[left]] += 1
                left += 1
            longest = max(longest, i - left + 1)
        return len(s) - longest
