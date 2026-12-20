class Solution:
    def canReach(self, s, minJump, maxJump):
        if s[-1] != "0":
            return False
        ok = bytearray(len(s))
        ok[0] = 1
        window = 0
        for i in range(minJump, len(s)):
            window += ok[i - minJump]
            if i > maxJump:
                window -= ok[i - maxJump - 1]
            if s[i] == "0" and window:
                ok[i] = 1
        return bool(ok[-1])
