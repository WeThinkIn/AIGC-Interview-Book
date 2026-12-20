class Solution:
    def reverseEvenLengthGroups(self, head):
        before = head
        size = 2
        while before.next:
            last = before
            count = 0
            while last.next and count < size:
                last = last.next
                count += 1
            if count & 1:
                before = last
            else:
                tail = cur = before.next
                prev = last.next
                for _ in range(count):
                    p = cur.next
                    cur.next = prev
                    prev, cur = cur, p
                before.next = prev
                before = tail
            size += 1
        return head
