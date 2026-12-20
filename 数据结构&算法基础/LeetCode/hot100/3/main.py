from collections import defaultdict


class Solution:
    def lengthOfLongestSubstring(self, s: str) -> int:
        # after[c] 是字符 c 上一次出现位置的后一位。
        after = [0] * 128 if s.isascii() else defaultdict(int)
        left = best = 0
        for end, c in enumerate(map(ord, s), 1):
            if after[c] > left:
                left = after[c]
            after[c] = end
            if end - left > best:
                best = end - left
        return best
