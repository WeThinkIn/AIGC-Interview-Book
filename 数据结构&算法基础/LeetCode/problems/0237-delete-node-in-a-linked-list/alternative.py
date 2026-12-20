class Solution:
    def deleteNode(self, node):
        after = node.next
        node.val, node.next = after.val, after.next
