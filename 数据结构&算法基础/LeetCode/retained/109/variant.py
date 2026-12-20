class Solution:
    def sortedListToBST(self, head):
        values = []
        while head:
            values.append(head.val)
            head = head.next

        def make(lo, hi):
            if lo >= hi:
                return None
            mid = (lo + hi) // 2
            node = TreeNode(values[mid])
            node.left = make(lo, mid)
            node.right = make(mid + 1, hi)
            return node

        return make(0, len(values))
