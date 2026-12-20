from random import random
from math import cos, sin, tau, sqrt


class Solution:
    def __init__(self, radius, x_center, y_center):
        self.r = radius
        self.x = x_center
        self.y = y_center

    def randPoint(self):
        angle = random() * tau
        distance = self.r * sqrt(random())
        return [self.x + distance * cos(angle), self.y + distance * sin(angle)]
