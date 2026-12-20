class Solution:
    def maximumNumber(self, num, change):
        out = list(num)
        started = False
        for i, c in enumerate(out):
            v = ord(c) - 48
            if change[v] > v:
                started = True
                out[i] = str(change[v])
            elif started and change[v] < v:
                break
        return "".join(out)
