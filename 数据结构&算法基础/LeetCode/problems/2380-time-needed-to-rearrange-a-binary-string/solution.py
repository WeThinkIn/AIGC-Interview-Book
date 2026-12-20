class Solution:
    def secondsToRemoveOccurrences(self, s):
        zeros = seconds = 0
        for c in s:
            if c == "0":
                zeros += 1
            elif zeros:
                seconds = max(seconds + 1, zeros)
        return seconds
