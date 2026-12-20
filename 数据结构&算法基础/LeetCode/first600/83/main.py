class Solution:
    def deleteDuplicates(self, head):
        node = head
        while node:
            after = node.next
            while after and after.val == node.val:
                after = after.next
            node.next = after
            node = after
        return head
