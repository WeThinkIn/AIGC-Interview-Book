class Solution:
    def minMeetingRooms(self, intervals):
        start = sorted(x for x, y in intervals)
        end = sorted(y for x, y in intervals)
        rooms = done = 0
        for x in start:
            if x >= end[done]:
                done += 1
            else:
                rooms += 1
        return rooms
