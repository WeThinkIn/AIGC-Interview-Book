class Solution:
    def wordBreak(self, s, wordDict):
        words = set(wordDict)
        lengths = sorted({len(w) for w in words})
        reachable = bytearray(len(s) + 1)
        reachable[0] = 1
        for end in range(1, len(s) + 1):
            for size in lengths:
                start = end - size
                if start < 0:
                    break
                if reachable[start] and s[start:end] in words:
                    reachable[end] = 1
                    break
        return bool(reachable[-1])
