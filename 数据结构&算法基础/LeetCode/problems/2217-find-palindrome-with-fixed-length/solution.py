class Solution:
    def kthPalindrome(self, queries, intLength):
        base = 10 ** ((intLength - 1) // 2)
        offset = 2 if intLength % 2 else 1
        out = []
        for q in queries:
            first = base + q - 1
            if first >= base * 10:
                out.append(-1)
                continue
            s = str(first)
            out.append(int(s + s[-offset::-1]))
        return out
