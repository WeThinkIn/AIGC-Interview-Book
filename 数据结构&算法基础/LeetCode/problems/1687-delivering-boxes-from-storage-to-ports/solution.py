from collections import deque


class Solution:
    def boxDelivering(self, boxes, portsCount, maxBoxes, maxWeight):
        n = len(boxes)
        q = deque([(0, 0, 0)])
        weight = changes = 0
        for i, (port, w) in enumerate(boxes, 1):
            weight += w
            if i > 1 and port != boxes[i - 2][0]:
                changes += 1
            while i - q[0][0] > maxBoxes or weight - q[0][1] > maxWeight:
                q.popleft()
            answer = changes + 2 + q[0][2]
            if i < n:
                value = answer - changes - int(port != boxes[i][0])
                while q and q[-1][2] >= value:
                    q.pop()
                q.append((i, weight, value))
        return answer
