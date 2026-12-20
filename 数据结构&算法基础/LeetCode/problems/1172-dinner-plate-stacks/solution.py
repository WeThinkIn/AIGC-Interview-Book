from heapq import heappop, heappush


class DinnerPlates:
    def __init__(self, capacity):
        self.cap = capacity
        self.rows = []
        self.space = []
        self.right = -1

    def push(self, val):
        if not self.space:
            heappush(self.space, len(self.rows))
            self.rows.append([])
        i = self.space[0]
        self.rows[i].append(val)
        if len(self.rows[i]) == self.cap:
            heappop(self.space)
        if i > self.right:
            self.right = i

    def pop(self):
        while self.right >= 0 and not self.rows[self.right]:
            self.right -= 1
        return self.popAtStack(self.right)

    def popAtStack(self, index):
        if not 0 <= index < len(self.rows) or not self.rows[index]:
            return -1
        row = self.rows[index]
        if len(row) == self.cap:
            heappush(self.space, index)
        return row.pop()
