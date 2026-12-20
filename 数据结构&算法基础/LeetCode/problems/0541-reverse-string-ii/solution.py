class Solution:
    def reverseStr(self, s, k):
        pieces = []
        for i in range(0, len(s), 2 * k):
            pieces.append(s[i : i + k][::-1])
            pieces.append(s[i + k : i + 2 * k])
        return "".join(pieces)
