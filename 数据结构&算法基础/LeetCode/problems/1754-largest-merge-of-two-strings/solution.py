class Solution:
    def largestMerge(self, word1, word2):
        ans = []
        while word1 and word2:
            if word1 < word2:
                word1, word2 = word2, word1
            ans.append(word1[0])
            word1 = word1[1:]
        return "".join(ans) + word1 + word2
