# 2349. 设计数字容器系统

[力扣中国站原题](https://leetcode.cn/problems/design-a-number-container-system/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

支持在任意下标填入或替换数字，并查找某个数字当前占用的最小下标。

## 按数字建下标堆，查询时清理过期记录

一张表保存每个下标的现值，每个数字另有一个下标小根堆。更新时只把下标加入新值的堆，查询时按现值表逐个弹掉失效堆顶。

## 为什么成立

每个当前有效的下标一定有对应堆记录。旧记录只有到堆顶时才影响最小值，清理后第一个有效堆顶就是答案。每个入堆项至多弹出一次。

## Python 3 实现

```python
from collections import defaultdict
from heapq import heappush, heappop


class NumberContainers:
    def __init__(self):
        self.values = {}
        self.indices = defaultdict(list)

    def change(self, index, number):
        if self.values.get(index) == number:
            return
        self.values[index] = number
        heappush(self.indices[number], index)

    def find(self, number):
        q = self.indices.get(number)
        while q and self.values[q[0]] != number:
            heappop(q)
        return q[0] if q else -1
```

时间为 单次均摊 O(log(q+1))，q 为操作次数，辅助空间为 O(q)。

## 边界与验证

改成相同数字时可直接忽略。数字从未出现或所有对应下标已经失效时返回负一。

本地通过 1 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 哈希表 · 有序集合 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
