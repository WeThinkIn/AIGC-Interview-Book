# 1499. 满足不等式的最大值

[力扣中国站原题](https://leetcode.cn/problems/max-value-of-equation/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

从横坐标严格递增的点中选取横向距离不超过 k 的一对，最大化纵坐标之和加横向距离。

## 分离左右点的贡献并维护单调队列

右点的贡献是 x+y，左点贡献为 y−x。按横坐标前进，移除超距的点，再取队首最大的左点贡献。

## 为什么成立

新点若贡献不低且位置更靠右，在任何未来窗口中都不比被淘汰的旧点差。队列头部始终是所有有效左点的最大贡献。

## Python 3 实现

```python
from collections import deque


class Solution:
    def findMaxValueOfEquation(self, points, k):
        q = deque()
        best = -float("inf")
        for x, y in points:
            while q and x - q[0][0] > k:
                q.popleft()
            if q:
                best = max(best, x + y + q[0][1])
            value = y - x
            while q and q[-1][1] <= value:
                q.pop()
            q.append((x, value))
        return best
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

先查询再加入当前点，确保两点不同。最优值可能为负，距离恰好为 k 时合法。

本地通过 2 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

队列 · 数组 · 滑动窗口 · 单调队列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
