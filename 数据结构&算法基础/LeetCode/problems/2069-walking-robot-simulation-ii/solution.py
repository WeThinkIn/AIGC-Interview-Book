class Robot:
    def __init__(self, width, height):
        self.w = width - 1
        self.h = height - 1
        self.perimeter = 2 * (self.w + self.h)
        self.d = 0

    def step(self, num):
        self.d = (self.d + num - 1) % self.perimeter + 1

    def _state(self):
        d, w, h = self.d, self.w, self.h
        if d <= w:
            return d, 0, "East"
        if d <= w + h:
            return w, d - w, "North"
        if d <= 2 * w + h:
            return 2 * w + h - d, h, "West"
        return 0, self.perimeter - d, "South"

    def getPos(self):
        x, y, _ = self._state()
        return [x, y]

    def getDir(self):
        return self._state()[2]
