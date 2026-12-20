class Solution:
    def getMaxRepetitions(self, s1, n1, s2, n2):
        if not set(s2) <= set(s1):
            return 0
        seen = {0: (0, 0)}
        j = done = blocks = 0
        while blocks < n1:
            for c in s1:
                if c == s2[j]:
                    j += 1
                    if j == len(s2):
                        done += 1
                        j = 0
            blocks += 1
            if j in seen:
                old, matched = seen[j]
                cycles = (n1 - blocks) // (blocks - old)
                blocks += cycles * (blocks - old)
                done += cycles * (done - matched)
            else:
                seen[j] = (blocks, done)
        return done // n2
