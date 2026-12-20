from heapq import heapify, heappush, heappop
from collections import defaultdict


class FoodRatings:
    def __init__(self, foods, cuisines, ratings):
        self.info = {}
        self.order = defaultdict(list)
        for name, kind, score in zip(foods, cuisines, ratings):
            self.info[name] = (kind, score)
            self.order[kind].append((-score, name))
        for q in self.order.values():
            heapify(q)

    def changeRating(self, food, newRating):
        kind, old = self.info[food]
        if old != newRating:
            self.info[food] = (kind, newRating)
            heappush(self.order[kind], (-newRating, food))

    def highestRated(self, cuisine):
        q = self.order[cuisine]
        while -q[0][0] != self.info[q[0][1]][1]:
            heappop(q)
        return q[0][1]
