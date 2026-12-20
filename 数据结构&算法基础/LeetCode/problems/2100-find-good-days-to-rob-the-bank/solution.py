class Solution:
    def goodDaysToRobBank(self, security, time):
        n = len(security)
        if time == 0:
            return list(range(n))
        if 2 * time >= n:
            return []
        ans = []
        rise = -1
        fall = -1
        for j in range(1, n):
            i = j - time
            if i > 0 and security[i] > security[i - 1]:
                rise = i
            if security[j] < security[j - 1]:
                fall = j
            if i >= time and rise <= i - time and fall <= i:
                ans.append(i)
        return ans
