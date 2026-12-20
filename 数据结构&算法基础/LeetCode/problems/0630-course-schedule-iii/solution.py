from heapq import heappush, heapreplace


class Solution:
    def scheduleCourse(self, courses):
        taken = []
        day = 0
        for duration, end in sorted(courses, key=lambda x: x[1]):
            if day + duration <= end:
                day += duration
                heappush(taken, -duration)
            elif taken and -taken[0] > duration:
                day += duration + heapreplace(taken, -duration)
        return len(taken)
