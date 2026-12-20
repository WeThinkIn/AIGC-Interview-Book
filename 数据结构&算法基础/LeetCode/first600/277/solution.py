class Solution:
    def findCelebrity(self, n):
        c = 0
        for x in range(1, n):
            if knows(c, x):
                c = x
        for x in range(n):
            if c != x and (knows(c, x) or not knows(x, c)):
                return -1
        return c
