from collections import defaultdict
from heapq import heapify, heappop, heappush


class MovieRentingSystem:
    def __init__(self, n, entries):
        self.prices = {}
        self.available = defaultdict(list)
        self.rented = []
        self.version = {}
        for shop, movie, price in entries:
            self.prices[shop, movie] = price
            self.version[shop, movie] = 0
            self.available[movie].append((price, shop, movie, 0))
        for heap in self.available.values():
            heapify(heap)

    def _top(self, heap):
        items = []
        while heap and len(items) < 5:
            item = heappop(heap)
            _, shop, movie, v = item
            if v == self.version[shop, movie]:
                items.append(item)
        for item in items:
            heappush(heap, item)
        return items

    def search(self, movie):
        return [shop for _, shop, _, _ in self._top(self.available.get(movie, []))]

    def _move(self, shop, movie, heap):
        key = shop, movie
        self.version[key] += 1
        heappush(heap, (self.prices[key], shop, movie, self.version[key]))

    def rent(self, shop, movie):
        self._move(shop, movie, self.rented)

    def drop(self, shop, movie):
        self._move(shop, movie, self.available[movie])

    def report(self):
        return [[shop, movie] for _, shop, movie, _ in self._top(self.rented)]
