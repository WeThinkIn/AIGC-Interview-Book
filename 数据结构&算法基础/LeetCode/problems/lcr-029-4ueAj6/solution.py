class Solution:
    def insert(self, head, insertVal):
        item = Node(insertVal)
        if head is None:
            item.next = item
            return item
        cur = head
        while True:
            nxt = cur.next
            if cur.val <= insertVal <= nxt.val:
                break
            if cur.val > nxt.val and (insertVal >= cur.val or insertVal <= nxt.val):
                break
            if nxt is head:
                break
            cur = nxt
        item.next = nxt
        cur.next = item
        return head
