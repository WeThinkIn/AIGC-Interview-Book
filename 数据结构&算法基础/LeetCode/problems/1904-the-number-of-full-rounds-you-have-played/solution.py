class Solution:
    def numberOfRounds(self, loginTime, logoutTime):
        def minutes(s):
            return int(s[:2]) * 60 + int(s[-2:])

        l = minutes(loginTime)
        r = minutes(logoutTime)
        if r < l:
            r += 1440
        return max(0, r // 15 - (l + 14) // 15)
