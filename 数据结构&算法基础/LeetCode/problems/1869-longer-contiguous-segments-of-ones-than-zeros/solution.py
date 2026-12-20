class Solution:
    def checkZeroOnes(self, s):
        best = [0, 0]
        last = ""
        length = 0
        for x in s:
            length = length + 1 if x == last else 1
            last = x
            j = x == "1"
            if length > best[j]:
                best[j] = length
        return best[1] > best[0]
