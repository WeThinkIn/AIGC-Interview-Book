class Solution:
    def removeNodes(self, head):
        prev = None
        while head:
            node = head
            head = head.next
            node.next = prev
            prev = node
        result = None
        while prev:
            node = prev
            prev = prev.next
            if result is None or node.val >= result.val:
                node.next = result
                result = node
        return result
