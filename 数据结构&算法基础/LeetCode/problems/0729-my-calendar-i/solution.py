from bisect import bisect_right


class MyCalendar:
    def __init__(self):
        self.ends = []

    def book(self, start, end):
        i = bisect_right(self.ends, start)
        if i % 2 or (i < len(self.ends) and self.ends[i] < end):
            return False
        self.ends[i:i] = [start, end]
        return True
