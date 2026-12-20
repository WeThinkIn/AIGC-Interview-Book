class Solution:
    def flipMatchVoyage(self, root, voyage):
        stack = [root]
        ans = []
        i = 0
        while stack:
            p = stack.pop()
            if p.val != voyage[i]:
                return [-1]
            i += 1
            if p.left and p.right and p.left.val != voyage[i]:
                ans.append(p.val)
                stack.append(p.left)
                stack.append(p.right)
            else:
                if p.right:
                    stack.append(p.right)
                if p.left:
                    stack.append(p.left)
        return ans
