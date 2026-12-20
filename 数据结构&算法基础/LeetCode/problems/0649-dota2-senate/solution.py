from collections import deque


class Solution:
    def predictPartyVictory(self, senate):
        radiant = deque(i for i, c in enumerate(senate) if c == "R")
        dire = deque(i for i, c in enumerate(senate) if c == "D")
        n = len(senate)
        while radiant and dire:
            i, j = radiant.popleft(), dire.popleft()
            if i < j:
                radiant.append(i + n)
            else:
                dire.append(j + n)
        return "Radiant" if radiant else "Dire"
