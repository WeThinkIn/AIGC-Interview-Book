class Solution:
    def busyStudent(self, startTime, endTime, queryTime):
        return sum(l <= queryTime <= r for l, r in zip(startTime, endTime))
