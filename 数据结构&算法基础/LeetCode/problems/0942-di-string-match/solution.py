class Solution:
    def diStringMatch(self, s):
        lo, hi = 0, len(s)
        answer = []
        for c in s:
            if c == "I":
                answer.append(lo)
                lo += 1
            else:
                answer.append(hi)
                hi -= 1
        answer.append(lo)
        return answer
