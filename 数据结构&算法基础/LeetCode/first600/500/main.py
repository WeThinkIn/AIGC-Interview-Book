class Solution:
    def findWords(self, words):
        row = {
            c: i
            for i, line in enumerate(("qwertyuiop", "asdfghjkl", "zxcvbnm"))
            for c in line
        }
        return [w for w in words if len({row[c] for c in w.lower()}) == 1]
