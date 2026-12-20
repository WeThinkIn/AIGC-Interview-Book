class Solution:
    def longestSubstring(self, s, k):
        def longest(text):
            if len(text) < k:
                return 0
            for c in set(text):
                if text.count(c) < k:
                    return max(longest(part) for part in text.split(c))
            return len(text)

        return longest(s)
