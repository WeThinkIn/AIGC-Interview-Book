class Solution:
    def mergeNodes(self, head):
        write = head
        node = head.next
        total = 0
        while node:
            if node.val:
                total += node.val
            else:
                write.val = total
                total = 0
                if node.next:
                    write.next = node
                    write = node
                else:
                    write.next = None
            node = node.next
        return head
