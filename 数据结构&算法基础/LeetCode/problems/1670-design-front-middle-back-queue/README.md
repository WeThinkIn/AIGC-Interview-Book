# 1670. 设计前中后队列

[力扣中国站原题](https://leetcode.cn/problems/design-front-middle-back-queue/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

实现支持在队首、中间和队尾插入或弹出元素的队列。

## 用两个双端队列保持左半段偏长一项

把完整队列分成前后两段，前段长度与后段相等或多一。前段末项就是应弹出的中间项，中间插入前先让前段长度等于原长度的一半向下取整。

## 为什么成立

跨段搬移只在两段相接的端点进行，拼接次序不变。每次插入或弹出只改动一个位置，至多再搬移一个元素就能恢复长度条件。

## Python 3 实现

```python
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
```

时间为 所有操作 O(1)，辅助空间为 O(n)。

## 边界与验证

有两个中间项时取靠前者。队列只有一项时后段为空，尾部弹出也必须从前段取。

本地通过 1 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 队列 · 数组 · 链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
