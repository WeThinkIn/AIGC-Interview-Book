# 2059. 转化数字的最小运算数

[力扣中国站原题](https://leetcode.cn/problems/minimum-operations-to-convert-number/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

给定一组操作数，可反复进行加、减或异或，求从起点变为目标的最少次数。

## 在可继续运算的数值范围内分层搜索

把零到一千内的整数视为可以继续转移的节点。每次枚举三种运算，先检查是否达到目标，再决定是否加入队列。

## 为什么成立

每条运算边的代价都是一，所以广度优先搜索第一次抵达目标的层数最小。越界的非目标数不能再运算，丢弃它们不会漏掉有效路径。

## Python 3 实现

```python
from collections import deque


class Solution:
    def minimumOperations(self, nums, start, goal):
        q = deque([(start, 0)])
        seen = bytearray(1001)
        seen[start] = 1
        while q:
            x, d = q.popleft()
            for v in nums:
                for y in (x + v, x - v, x ^ v):
                    if y == goal:
                        return d + 1
                    if 0 <= y <= 1000 and not seen[y]:
                        seen[y] = 1
                        q.append((y, d + 1))
        return -1
```

时间为 O(nU)，U=1001，辅助空间为 O(U)。

## 边界与验证

目标本身可以在范围外，必须先判命中再判范围。已访问节点无需重复扩展。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
