class Solution:
    def reorderList(self, head):
        items = []
        while head:
            items.append(head)
            head = head.next
        if not items:
            return
        i, j = 0, len(items) - 1
        while i < j:
            items[i].next = items[j]
            i += 1
            if i == j:
                break
            items[j].next = items[i]
            j -= 1
        items[i].next = None
