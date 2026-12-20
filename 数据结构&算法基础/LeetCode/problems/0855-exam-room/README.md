# 855. 考场就座

[力扣中国站原题](https://leetcode.cn/problems/exam-room/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

每次找离最近有人座位最远的空位，同距选较小编号，并支持离座。

## 用最大间距堆和相邻座位映射维护空段

已占座位与两个虚拟边界把整排划成空段。堆里保存每段最优候选，按距离降序、下标升序排列。落座拆成两段，离座把相邻两段合并。

## 为什么成立

内部段在中点最远，首尾段在外端最远。只要左右端点仍相邻，这个候选就仍然准确；过期段在弹出时丢弃。每次操作只增加常数个记录，所以所有过期记录只带来摊还的堆开销。

## Python 3 实现

```python
from heapq import heappush, heappop


class ExamRoom:
    def __init__(self, n):
        self.n = n
        self.gaps = []
        self.left = {}
        self.right = {}
        self._join(-1, n)

    def _join(self, a, b):
        self.right[a] = b
        self.left[b] = a
        if b - a < 2:
            return
        seat = 0 if a == -1 else self.n - 1 if b == self.n else (a + b) // 2
        distance = b if a == -1 else seat - a
        heappush(self.gaps, (-distance, seat, a, b))

    def seat(self):
        while self.gaps:
            _, pos, a, b = heappop(self.gaps)
            if self.right.get(a) == b:
                self._join(a, pos)
                self._join(pos, b)
                return pos

    def leave(self, p):
        self._join(self.left.pop(p), self.right.pop(p))
```

时间为 单次摊还 O(log Q)，Q 为操作数，辅助空间为 O(Q)。

## 边界与验证

人数为空时先选零。即使一段没有空位也需维护端点邻接关系，后续离座时才可正确合并。

本地通过 1 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 有序集合 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
