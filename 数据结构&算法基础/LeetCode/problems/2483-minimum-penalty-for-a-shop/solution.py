class Solution:
    def bestClosingTime(self, customers):
        best = score = hour = 0
        for t, c in enumerate(customers, 1):
            score += 1 if c == "Y" else -1
            if score > best:
                best = score
                hour = t
        return hour
