# 1912. 设计电影租借系统

[力扣中国站原题](https://leetcode.cn/problems/design-movie-rental-system/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

维护电影租借和归还，支持查询某部影片的最低价商店及当前已租出的最低价影片记录。

## 按电影和借出状态分堆，用版本号淘汰旧记录

每部电影单独维护未租出的堆，所有已租记录共用另一个堆。借还时增加该副本的版本号并压入新堆，查询弹出至多五条有效记录，随后放回。

## 为什么成立

每份副本只会有一个最新版本，且它所在的堆对应当前状态。按价格、商店、电影编号排序并跳过过期版本后，取出的有效记录恰好是题意要求的前五个。每条过期记录只被清除一次。

## Python 3 实现

```python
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
```

时间为 初始化 O(E)，每次操作均摊 O(log(E+Q))，辅助空间为 O(E+Q)，E 为库存数，Q 为操作数。

## 边界与验证

归还后再次借出同一部电影时，旧记录不会重新有效。查询本身不改变有效库存。

本地通过 1 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 数组 · 哈希表 · 有序集合

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
