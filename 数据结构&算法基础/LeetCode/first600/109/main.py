class Solution:
    def sortedListToBST(self, head):
        cur, length = head, 0
        while cur:
            length += 1
            cur = cur.next

        def build(size):
            nonlocal head
            if not size:
                return None
            half = size // 2
            left = build(half)
            node = TreeNode(head.val)
            head = head.next
            node.left = left
            node.right = build(size - half - 1)
            return node

        return build(length)
