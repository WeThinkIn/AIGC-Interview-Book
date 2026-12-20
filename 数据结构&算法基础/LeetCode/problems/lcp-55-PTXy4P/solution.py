class Solution:
    def getMinimumTime(self, time, fruits, limit):
        return sum(time[kind] * ((qty + limit - 1) // limit) for kind, qty in fruits)
