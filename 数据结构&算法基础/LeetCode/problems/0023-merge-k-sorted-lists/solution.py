from heapq import heapify, heappop, heapreplace


class Solution:
    def mergeKLists(self, lists):
        heap = [(head.val, i, head) for i, head in enumerate(lists) if head]
        heapify(heap)
        dummy = tail = ListNode(0)
        while heap:
            _, i, node = heap[0]
            if node.next:
                heapreplace(heap, (node.next.val, i, node.next))
            else:
                heappop(heap)
            tail.next = node
            tail = node
        return dummy.next
