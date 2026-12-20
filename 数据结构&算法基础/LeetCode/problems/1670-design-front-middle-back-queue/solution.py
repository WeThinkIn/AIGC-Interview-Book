from collections import deque


class FrontMiddleBackQueue:
    def __init__(self):
        self.a = deque()
        self.b = deque()

    def _fix(self):
        if len(self.a) > len(self.b) + 1:
            self.b.appendleft(self.a.pop())
        elif len(self.a) < len(self.b):
            self.a.append(self.b.popleft())

    def pushFront(self, val):
        self.a.appendleft(val)
        self._fix()

    def pushMiddle(self, val):
        if len(self.a) > len(self.b):
            self.b.appendleft(self.a.pop())
        self.a.append(val)

    def pushBack(self, val):
        self.b.append(val)
        self._fix()

    def popFront(self):
        if not self.a:
            return -1
        v = self.a.popleft()
        self._fix()
        return v

    def popMiddle(self):
        if not self.a:
            return -1
        v = self.a.pop()
        self._fix()
        return v

    def popBack(self):
        if not self.a:
            return -1
        v = (self.b or self.a).pop()
        self._fix()
        return v
