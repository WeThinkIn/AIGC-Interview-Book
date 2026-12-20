from collections import Counter


class Solution:
    def longestPalindrome(self, words):
        freq = Counter(words)
        length = center = 0
        for w, count in freq.items():
            a, b = w
            if a == b:
                length += count // 2 * 4
                if count % 2:
                    center = 2
            elif a < b:
                length += min(count, freq[b + a]) * 4
        return length + center
