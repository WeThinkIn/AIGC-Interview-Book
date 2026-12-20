class Solution:
    def canAttendMeetings(self, intervals):
        intervals.sort()
        return all(
            intervals[i][0] >= intervals[i - 1][1] for i in range(1, len(intervals))
        )
