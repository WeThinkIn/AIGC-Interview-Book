# 210. 课程表 II

[力扣中国站原题](https://leetcode.cn/problems/course-schedule-ii/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0201-0300.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/course-schedule-ii/submissions/764158849/)已核对 48/48 个用例。运行时间 2 ms，击败 **75.52%**，内存 20 MB，击败 94.85%。 [查看同语言对比](../../官方判题.md)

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

## 对照实现 · 沿依赖方向遍历，退出节点时生成顺序

每门课保存它依赖的课。显式栈先处理所有先修课，退出时把本课写入结果。用三种颜色区分未见、当前路径中和已完成。

若再次进入当前路径上的节点，依赖链成环。没有环时，退出某门课时其依赖都已完成，按照退出顺序即可学习。

时间为 O(n+m)，辅助空间为 O(n+m)。用按位取反保存退出标记，使编号为零的课程也有独立标记。已经完成的公共依赖只处理一次。

```python
class Solution:
    def findOrder(self, numCourses, prerequisites):
        g = [[] for _ in range(numCourses)]
        for b, a in prerequisites:
            g[b].append(a)
        color = bytearray(numCourses)
        out = []
        for i in range(numCourses):
            if color[i]:
                continue
            todo = [i]
            while todo:
                x = todo.pop()
                if x < 0:
                    color[~x] = 2
                    out.append(~x)
                elif color[x] == 1:
                    return []
                elif not color[x]:
                    color[x] = 1
                    todo.append(~x)
                    todo.extend(g[x])
        return out
```

## 边界与验证

先修关系给出的第一项是后修课程。无任何依赖的课程也应出现在结果里。

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 图 · 拓扑排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
