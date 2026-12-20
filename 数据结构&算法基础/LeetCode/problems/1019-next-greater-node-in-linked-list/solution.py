class Solution:
    def nextLargerNodes(self, head):
        ans = []
        stack = []
        while head:
            v = head.val
            while stack and stack[-1][1] < v:
                i, _ = stack.pop()
                ans[i] = v
            stack.append((len(ans), v))
            ans.append(0)
            head = head.next
        return ans
