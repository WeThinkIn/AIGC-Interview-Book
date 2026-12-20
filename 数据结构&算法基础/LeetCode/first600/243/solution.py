class Solution:
    def shortestDistance(self, wordsDict, word1, word2):
        a = b = -1
        ans = len(wordsDict)
        for i, w in enumerate(wordsDict):
            if w == word1:
                a = i
                if b >= 0:
                    ans = min(ans, i - b)
            elif w == word2:
                b = i
                if a >= 0:
                    ans = min(ans, i - a)
        return ans
