# 1157. 子数组中占绝大多数的元素

[力扣中国站原题](https://leetcode.cn/problems/online-majority-element-in-subarray/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

多次查询闭区间内出现次数至少为指定阈值的元素，阈值严格大于区间长度的一半。

## 线段树抵消异值对，再二分核验真实频次

线段树各节点保存不同元素成对抵消后剩下的候选和余量。合并查询覆盖的各段得到候选，再从它的下标表二分求区间内真实次数。

## 为什么成立

删除两个不同值至多删除一个绝对多数元素，因而只要存在绝对多数，它在任意抵消顺序下都不会消失。剩余候选仍需核对出现次数以满足更高阈值。

## Python 3 实现

```python
from bisect import bisect_left, bisect_right
from collections import defaultdict


class MajorityChecker:
    @staticmethod
    def merge(a, b):
        x, k = a
        y, v = b
        if x == y:
            return x, k + v
        if k >= v:
            return x, k - v
        return y, v - k

    def __init__(self, arr):
        n = 1 << (len(arr) - 1).bit_length()
        self.n = n
        self.idx = defaultdict(list)
        self.tree = [(0, 0)] * (2 * n)
        for i, x in enumerate(arr):
            self.idx[x].append(i)
            self.tree[i + n] = (x, 1)
        for i in range(n - 1, 0, -1):
            self.tree[i] = self.merge(self.tree[i * 2], self.tree[i * 2 + 1])

    def query(self, left, right, threshold):
        a, b = left + self.n, right + self.n + 1
        result = (0, 0)
        while a < b:
            if a % 2:
                result = self.merge(result, self.tree[a])
                a += 1
            if b % 2:
                b -= 1
                result = self.merge(result, self.tree[b])
            a //= 2
            b //= 2
        x, k = result
        if not k:
            return -1
        entries = self.idx[x]
        return (
            x
            if bisect_right(entries, right) - bisect_left(entries, left) >= threshold
            else -1
        )
```

时间为 构造 O(n)，每次查询 O(log n)，辅助空间为 O(n)。

## 边界与验证

不能把抵消余量当成频次。没有剩余候选或真实次数不足时返回负一。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 树状数组 · 线段树 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
