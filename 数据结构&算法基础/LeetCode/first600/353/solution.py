from collections import deque


class SnakeGame:
    def __init__(self, width, height, food):
        self.w, self.h = width, height
        self.food = food
        self.parts = deque([(0, 0)])
        self.taken = {(0, 0)}
        self.score = 0
        self.dead = False

    def move(self, direction):
        if self.dead:
            return -1
        dx, dy = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}[direction]
        x, y = self.parts[-1]
        x += dx
        y += dy
        head = x, y
        grow = self.score < len(self.food) and [x, y] == self.food[self.score]
        if not (0 <= x < self.h and 0 <= y < self.w) or (
            head in self.taken and (grow or head != self.parts[0])
        ):
            self.dead = True
            return -1
        if grow:
            self.score += 1
        else:
            self.taken.remove(self.parts.popleft())
        self.parts.append(head)
        self.taken.add(head)
        return self.score
