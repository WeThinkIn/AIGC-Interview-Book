class Solution:
    def longestAwesome(self, s):
        first = [len(s)] * 1024
        first[0] = -1
        bits = [1 << i for i in range(10)]
        state = ans = 0
        for i, x in enumerate(s):
            state ^= bits[ord(x) - 48]
            if first[state] > i:
                first[state] = i
            ans = max(ans, i - first[state])
            for bit in bits:
                d = i - first[state ^ bit]
                if d > ans:
                    ans = d
        return ans
