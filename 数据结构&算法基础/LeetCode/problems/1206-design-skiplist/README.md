# 1206. 设计跳表

[力扣中国站原题](https://leetcode.cn/problems/design-skiplist/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

不借助有序容器实现跳表，支持查找、插入及删除一个副本。

## 用多层有序链表加速定位

每个节点保存多个层次的后继指针。用移位异或伪随机序列产生近似几何分布的层高，查找时从顶层开始，记录每层最后一个严格小于目标的节点。

## 为什么成立

高层是底层的有序子序列，前进时跳过的值都小于目标，下沉不会错过目标。插入和删除只需在相关层的前驱处接入或绕过节点，就能保持每层有序。

## Python 3 实现

```python
class Skiplist:
    class Node:
        __slots__ = ("value", "links", "count")

        def __init__(self, x, h):
            self.value = x
            self.links = [None] * h
            self.count = 1

    def __init__(self):
        self.head = self.Node(-1, 20)
        self.height = 1
        self.seed = 2463534242

    def _level(self):
        x = self.seed
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        self.seed = x
        h = 1
        while h < 20 and x & 1:
            h += 1
            x >>= 1
        return h

    def _before(self, v):
        prev = [self.head] * self.height
        p = self.head
        for i in range(self.height - 1, -1, -1):
            q = p.links[i]
            while q and q.value < v:
                p = q
                q = p.links[i]
            prev[i] = p
        return prev, p.links[0]

    def search(self, target):
        _, q = self._before(target)
        return q is not None and q.value == target

    def add(self, num):
        prev, q = self._before(num)
        if q and q.value == num:
            q.count += 1
            return
        h = self._level()
        if h > self.height:
            prev.extend([self.head] * (h - self.height))
            self.height = h
        node = self.Node(num, h)
        for i in range(h):
            node.links[i] = prev[i].links[i]
            prev[i].links[i] = node

    def erase(self, num):
        prev, q = self._before(num)
        if not q or q.value != num:
            return False
        q.count -= 1
        if not q.count:
            for i, nxt in enumerate(q.links):
                prev[i].links[i] = nxt
            while self.height > 1 and not self.head.links[self.height - 1]:
                self.height -= 1
        return True
```

时间为 平均 O(log(u+1))，最坏 O(u)，辅助空间为 平均 O(u)，u 为不同值数。

## 边界与验证

同值用计数保存，删除最后一个副本才修改指针。题目最多五万次操作，层高限制为二十。伪随机层高给出平均性能，不承诺单次最坏对数时间。

本地通过 1 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
