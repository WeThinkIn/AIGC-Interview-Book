class Solution:
    def findLongestWord(self, s, dictionary):
        best = ""
        for word in dictionary:
            if (
                len(word) > len(s)
                or len(word) < len(best)
                or (len(word) == len(best) and word >= best)
            ):
                continue
            it = iter(s)
            if all(c in it for c in word):
                best = word
        return best
