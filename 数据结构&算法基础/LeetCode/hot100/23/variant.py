class Solution:
    def mergeKLists(self, lists):
        if not lists:
            return None
        heads = lists.copy()
        stride = 1
        dummy = ListNode(0)
        while stride < len(heads):
            for i in range(0, len(heads) - stride, 2 * stride):
                a, b = heads[i], heads[i + stride]
                tail = dummy
                while a and b:
                    if a.val <= b.val:
                        tail.next = a
                        a = a.next
                    else:
                        tail.next = b
                        b = b.next
                    tail = tail.next
                tail.next = a or b
                heads[i] = dummy.next
            stride *= 2
        return heads[0]
