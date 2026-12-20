from collections import Counter


class Solution:
    def minGroupsForValidAssignment(self, balls):
        freq = list(Counter(balls).values())
        for size in range(min(freq), 0, -1):
            groups = 0
            for count in freq:
                need = (count + size) // (size + 1)
                if need * size > count:
                    break
                groups += need
            else:
                return groups
