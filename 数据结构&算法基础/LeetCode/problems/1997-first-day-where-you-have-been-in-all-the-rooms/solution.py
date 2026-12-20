class Solution:
    def firstDayBeenInAllRooms(self, nextVisit):
        first = [0] * len(nextVisit)
        for i in range(len(nextVisit) - 1):
            first[i + 1] = (2 * first[i] - first[nextVisit[i]] + 2) % 1000000007
        return first[-1]
