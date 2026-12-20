class Solution:
    def removeOccurrences(self, s, part):
        m = len(part)
        fail = [0] * m
        j = 0
        for i in range(1, m):
            while j and part[i] != part[j]:
                j = fail[j - 1]
            j += part[i] == part[j]
            fail[i] = j
        stack = []
        lens = [0]
        for c in s:
            j = lens[-1]
            while j and c != part[j]:
                j = fail[j - 1]
            j += c == part[j]
            stack.append(c)
            lens.append(j)
            if j == m:
                del stack[-m:]
                del lens[-m:]
        return "".join(stack)
