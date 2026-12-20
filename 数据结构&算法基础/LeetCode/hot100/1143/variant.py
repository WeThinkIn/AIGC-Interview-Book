class Solution:
    def longestCommonSubsequence(self, text1, text2):
        if len(text1) < len(text2):
            text1, text2 = text2, text1
        row = [0] * (len(text2) + 1)
        for x in text1:
            prev = 0
            for j, y in enumerate(text2, 1):
                above = row[j]
                if x == y:
                    row[j] = prev + 1
                elif row[j - 1] > above:
                    row[j] = row[j - 1]
                prev = above
        return row[-1]
