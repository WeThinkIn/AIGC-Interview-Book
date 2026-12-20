class Solution:
    def shortestWordDistance(self, wordsDict, word1, word2):
        last = -1
        best = len(wordsDict)
        for i, w in enumerate(wordsDict):
            if w != word1 and w != word2:
                continue
            if last >= 0 and (word1 == word2 or wordsDict[last] != w):
                best = min(best, i - last)
            last = i
        return best
