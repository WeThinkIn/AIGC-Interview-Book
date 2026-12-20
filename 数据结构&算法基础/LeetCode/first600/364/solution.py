class Solution:
    def depthSumInverse(self, nestedList):
        level = nestedList
        total = ans = 0
        while level:
            nxt = []
            for x in level:
                if x.isInteger():
                    total += x.getInteger()
                else:
                    nxt.extend(x.getList())
            ans += total
            level = nxt
        return ans
