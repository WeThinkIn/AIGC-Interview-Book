# 1462. 课程表 IV

[力扣中国站原题](https://leetcode.cn/problems/course-schedule-iv/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

对无环的课程依赖图，多次判断某课程是否为另一课程的直接或间接先修课程。

## 按拓扑顺序传播先修课程位集合

给每门课保存一个先修课程位集合。按拓扑顺序取出入度为零的课程，将它自身与已有的全部先修课程传播到后继。

## 为什么成立

节点出队时所有前驱都已经处理完。进入它的任意依赖路径都以某个前驱为最后一步，前驱集合与前驱自身的并集恰好覆盖所有先修课。w 表示机器字位数，q 为查询数。

## Python 3 实现

```python
from collections import deque


class Solution:
    def checkIfPrerequisite(self, numCourses, prerequisites, queries):
        edges = [[] for _ in range(numCourses)]
        degree = [0] * numCourses
        prior = [0] * numCourses
        for a, b in prerequisites:
            edges[a].append(b)
            degree[b] += 1
        todo = deque(i for i, d in enumerate(degree) if d == 0)
        while todo:
            u = todo.popleft()
            mask = prior[u] | (1 << u)
            for v in edges[u]:
                prior[v] |= mask
                degree[v] -= 1
                if degree[v] == 0:
                    todo.append(v)
        return [bool(prior[v] & (1 << u)) for u, v in queries]
```

时间为 O(n+(E+q)⌈n/w⌉)，辅助空间为 O(n+E+n⌈n/w⌉) 个机器字。

## 边界与验证

边的方向是由先修课指向后续课程。不要预先把课程自己加入它的先修集合。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 图 · 拓扑排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
