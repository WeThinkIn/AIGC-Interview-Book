class Solution:
    def isStrobogrammatic(self, num):
        pair = {"0": "0", "1": "1", "6": "9", "8": "8", "9": "6"}
        return all(pair.get(c) == num[-1 - i] for i, c in enumerate(num))
