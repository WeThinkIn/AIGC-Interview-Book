class Solution:
    def findContentChildren(self, g, s):
        g.sort()
        s.sort()
        i = 0
        for size in s:
            if size >= g[i]:
                i += 1
                if i == len(g):
                    break
        return i
