# 1687. 从仓库到码头运输箱子

[力扣中国站原题](https://leetcode.cn/problems/delivering-boxes-from-storage-to-ports/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

按顺序运输所有箱子，每趟受载重和箱数限制，最小化仓库和码头之间以及码头之间的总移动次数。

## 分离趟内换港次数并用单调队列选起点

设前 i 箱相邻换港次数为 C(i)，最优费用为 F(i)。最后一趟从第 j+1 箱开始时总费用为 C(i)+2+F(j)−C(j+1)。以末两项为键维护合法起点的递增队列。

## 为什么成立

仓库到首港、末港回仓各需一步，额外移动只发生在本趟相邻箱子换港时，恰为两个前缀之差。由于箱重为正，过期起点以后也无效。更晚且代价更低的起点始终不差。

## Python 3 实现

```python
from collections import deque


class Solution:
    def boxDelivering(self, boxes, portsCount, maxBoxes, maxWeight):
        n = len(boxes)
        q = deque([(0, 0, 0)])
        weight = changes = 0
        for i, (port, w) in enumerate(boxes, 1):
            weight += w
            if i > 1 and port != boxes[i - 2][0]:
                changes += 1
            while i - q[0][0] > maxBoxes or weight - q[0][1] > maxWeight:
                q.popleft()
            answer = changes + 2 + q[0][2]
            if i < n:
                value = answer - changes - int(port != boxes[i][0])
                while q and q[-1][2] >= value:
                    q.pop()
                q.append((i, weight, value))
        return answer
```

时间为 O(n)，辅助空间为 O(min(n,B))，B 为单趟箱数上限。

## 边界与验证

起点前面一次换港不能计入当前趟。所有箱子都能独立装车，处理每箱时至少有一个合法起点。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

线段树 · 队列 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
