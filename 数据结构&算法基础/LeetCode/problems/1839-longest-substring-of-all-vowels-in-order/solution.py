class Solution:
    def longestBeautifulSubstring(self, word):
        best = groups = 0
        start = 0
        for i, ch in enumerate(word):
            if i == 0 or ch < word[i - 1]:
                start = i
                groups = 1
            elif ch > word[i - 1]:
                groups += 1
            if groups == 5:
                best = max(best, i - start + 1)
        return best
