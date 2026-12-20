class Solution:
    def convertTime(self, current, correct):
        def minutes(s):
            return int(s[:2]) * 60 + int(s[3:])

        left = minutes(correct) - minutes(current)
        steps = 0
        for size in (60, 15, 5, 1):
            count, left = divmod(left, size)
            steps += count
        return steps
