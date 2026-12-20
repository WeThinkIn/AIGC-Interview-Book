from collections import Counter


class Solution:
    def getHint(self, secret, guess):
        same = sum(a == b for a, b in zip(secret, guess))
        matched = sum((Counter(secret) & Counter(guess)).values())
        return f"{same}A{matched - same}B"
