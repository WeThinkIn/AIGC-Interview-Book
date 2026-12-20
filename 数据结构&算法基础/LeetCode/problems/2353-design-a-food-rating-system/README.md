# 2353. 设计食物评分系统

[力扣中国站原题](https://leetcode.cn/problems/design-a-food-rating-system/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

支持更新菜品评分，并按菜系查询当前最高分菜品，同分取名字字典序最小者。

## 按菜系建评分堆并延迟清理旧分数

保存每道菜的现有评分和菜系，每个菜系用负评分与菜名组成小根堆。更新时加入新记录，查询时弹掉和现有评分不匹配的堆顶。

## 为什么成立

所有最新评分都在对应堆里，堆按评分降序、名字升序排列。清除顶部的过期记录后，排在最前的有效记录就满足两层优先级，每条过期记录最多被清理一次。

## Python 3 实现

```python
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
```

时间为 初始化 O(n)，后续每次均摊 O(log(n+q))，辅助空间为 O(n + q)。

## 边界与验证

评分可能下降也可能回到历史值，同名同分的旧记录与当前答案等价。题目保证查询菜系至少有一道菜。

本地通过 1 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
