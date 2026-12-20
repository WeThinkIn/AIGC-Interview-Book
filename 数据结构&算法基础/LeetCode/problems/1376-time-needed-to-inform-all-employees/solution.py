class Solution:
    def numOfMinutes(self, n, headID, manager, informTime):
        children = [[] for _ in range(n)]
        for i, p in enumerate(manager):
            if p != -1:
                children[p].append(i)
        stack = [(headID, 0)]
        ans = 0
        while stack:
            i, t = stack.pop()
            ans = max(ans, t)
            end = t + informTime[i]
            for j in children[i]:
                stack.append((j, end))
        return ans
