class Solution:
    def rangeSumBST(self, root, low, high):
        stack = [root]
        answer = 0
        while stack:
            p = stack.pop()
            if low <= p.val <= high:
                answer += p.val
            if p.val > low and p.left:
                stack.append(p.left)
            if p.val < high and p.right:
                stack.append(p.right)
        return answer
