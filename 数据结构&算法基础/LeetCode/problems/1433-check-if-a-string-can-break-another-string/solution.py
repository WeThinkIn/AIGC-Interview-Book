class Solution:
    def checkIfCanBreak(self, s1, s2):
        diff = [0] * 26
        for x, y in zip(s1, s2):
            diff[ord(x) - 97] += 1
            diff[ord(y) - 97] -= 1
        balance = 0
        pos = neg = False
        for d in diff:
            balance += d
            if balance > 0:
                pos = True
            elif balance < 0:
                neg = True
            if pos and neg:
                return False
        return True
