class Solution:
    def reformatDate(self, date):
        day, month, year = date.split()
        months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
        return f"{year}-{months.index(month) + 1:02d}-{int(day[:-2]):02d}"
