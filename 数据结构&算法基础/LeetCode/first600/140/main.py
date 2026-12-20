class Solution:
    def wordBreak(self, s, wordDict):
        words = set(wordDict)
        widths = sorted(set(map(len, words)))
        n = len(s)
        tails = [[] for _ in range(n + 1)]
        tails[n] = [""]
        for i in range(n - 1, -1, -1):
            for length in widths:
                j = i + length
                if j > n:
                    break
                if tails[j] and s[i:j] in words:
                    word = s[i:j]
                    tails[i].extend(
                        word + " " + rest if rest else word for rest in tails[j]
                    )
        return tails[0]
