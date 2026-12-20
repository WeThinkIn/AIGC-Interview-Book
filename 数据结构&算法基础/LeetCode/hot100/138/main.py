class Solution:
    def copyRandomList(self, head):
        cur = head
        while cur:
            copy = Node(cur.val)
            copy.next = cur.next
            cur.next = copy
            cur = copy.next
        cur = head
        while cur:
            if cur.random:
                cur.next.random = cur.random.next
            cur = cur.next.next
        first = head.next if head else None
        cur = head
        while cur:
            copy = cur.next
            cur.next = copy.next
            cur = cur.next
            copy.next = cur.next if cur else None
        return first
