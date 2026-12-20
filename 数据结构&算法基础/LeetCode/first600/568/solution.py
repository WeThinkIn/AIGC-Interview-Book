class Solution:
    def maxVacationDays(self, flights, days):
        n = len(days)
        score = [0] + [-1] * (n - 1)
        for week in range(len(days[0])):
            future = [-1] * n
            for city, value in enumerate(score):
                if value < 0:
                    continue
                for dest, allowed in enumerate(flights[city]):
                    if allowed or dest == city:
                        future[dest] = max(future[dest], value + days[dest][week])
            score = future
        return max(score)
