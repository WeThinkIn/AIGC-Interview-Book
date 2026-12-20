class Solution:
    def checkDistances(self, s, distance):
        seen = {}
        for i, c in enumerate(s):
            if c in seen:
                if i - seen[c] - 1 != distance[ord(c) - 97]:
                    return False
            else:
                seen[c] = i
        return True
