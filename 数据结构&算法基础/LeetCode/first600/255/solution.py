class Solution:
    def verifyPreorder(self, preorder):
        low = float("-inf")
        path = []
        for x in preorder:
            if x < low:
                return False
            while path and x > path[-1]:
                low = path.pop()
            path.append(x)
        return True
