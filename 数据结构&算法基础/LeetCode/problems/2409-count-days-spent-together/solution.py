from datetime import date


class Solution:
    def countDaysTogether(self, arriveAlice, leaveAlice, arriveBob, leaveBob):
        def day(s):
            return date.fromisoformat("2023-" + s)

        return max(
            0,
            (day(min(leaveAlice, leaveBob)) - day(max(arriveAlice, arriveBob))).days
            + 1,
        )
