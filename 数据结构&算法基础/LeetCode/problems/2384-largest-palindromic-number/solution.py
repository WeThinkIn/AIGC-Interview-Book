from collections import Counter


class Solution:
    def largestPalindromic(self, num):
        count = Counter(num)
        half = ""
        mid = ""
        for c in "9876543210":
            pairs, odd = divmod(count[c], 2)
            if c != "0" or half:
                half += c * pairs
            if odd and not mid:
                mid = c
        return half + mid + half[::-1] or "0"
