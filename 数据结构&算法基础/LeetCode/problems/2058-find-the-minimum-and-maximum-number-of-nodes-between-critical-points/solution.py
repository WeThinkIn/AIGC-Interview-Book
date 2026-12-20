class Solution:
    def nodesBetweenCriticalPoints(self, head):
        a, b = head, head.next
        first = last = 0
        gap = float("inf")
        i = 1
        while b and b.next:
            c = b.next
            if a.val < b.val > c.val or a.val > b.val < c.val:
                if last:
                    gap = min(gap, i - last)
                else:
                    first = i
                last = i
            i += 1
            a, b = b, c
        return [-1, -1] if first == last else [gap, last - first]
