class Solution:
    def validWordSquare(self, words):
        n = len(words)
        for i, row in enumerate(words):
            for j, c in enumerate(row):
                if j >= n or len(words[j]) <= i or words[j][i] != c:
                    return False
        return True
