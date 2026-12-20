class Solution:
    def reverseBookList(self, head):
        values = []
        while head:
            values.append(head.val)
            head = head.next
        values.reverse()
        return values
