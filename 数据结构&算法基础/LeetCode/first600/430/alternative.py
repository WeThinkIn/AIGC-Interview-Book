class Solution:
    def flatten(self, head):
        p = head
        while p:
            if p.child:
                child = p.child
                end = child
                while end.next:
                    end = end.next
                end.next = p.next
                if p.next:
                    p.next.prev = end
                p.next = child
                child.prev = p
                p.child = None
            p = p.next
        return head
