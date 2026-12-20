# LCR 113. 课程表 II

[力扣中国站原题](https://leetcode.cn/problems/QA2IGt/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

返回能完成所有课程的一种顺序，无解时返回空数组。

## 用已完成的课程释放后继的入度

从先修课向依赖它的课程连边。把所有入度为零的课程放入结果列表，依次处理并追加新解锁的课程。

## 为什么成立

每个入列的课程都已经满足全部先修条件。若未能处理所有课程，剩余图中每个节点都有未满足的依赖，沿前驱回溯必然遇到环。

## Python 3 实现

```python
class Solution:
    def findOrder(self, numCourses, prerequisites):
        adj = [[] for _ in range(numCourses)]
        indeg = [0] * numCourses
        for b, a in prerequisites:
            adj[a].append(b)
            indeg[b] += 1
        order = [i for i, d in enumerate(indeg) if d == 0]
        for u in order:
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    order.append(v)
        return order if len(order) == numCourses else []
```

时间为 O(V+E)，辅助空间为 O(V+E)。

## 边界与验证

先修关系给出的第一项是后修课程。无任何依赖的课程也应出现在结果里。

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 图 · 拓扑排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
