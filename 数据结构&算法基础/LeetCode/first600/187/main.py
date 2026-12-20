class Solution:
    def findRepeatedDnaSequences(self, s):
        seen, repeated = set(), set()
        for i in range(len(s) - 9):
            word = s[i : i + 10]
            if word in seen:
                repeated.add(word)
            else:
                seen.add(word)
        return list(repeated)
