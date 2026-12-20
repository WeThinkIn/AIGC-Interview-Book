class Solution:
    def depthSum(self, nestedList):
        level = nestedList
        depth = 1
        ans = 0
        while level:
            nxt = []
            for item in level:
                if item.isInteger():
                    ans += depth * item.getInteger()
                else:
                    nxt.extend(item.getList())
            level = nxt
            depth += 1
        return ans
