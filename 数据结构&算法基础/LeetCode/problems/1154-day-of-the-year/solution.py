from datetime import date as Date


class Solution:
    def dayOfYear(self, date):
        day = Date.fromisoformat(date)
        return (day - Date(day.year, 1, 1)).days + 1
