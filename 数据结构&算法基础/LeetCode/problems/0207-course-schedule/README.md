# 207. 课程表

[力扣中国站原题](https://leetcode.cn/problems/course-schedule/) · 中等 · 图论 · [主实现](solution.py) · [对照实现](alternative.py) · [同类题](../../Hot100.md)

本次实测优先选用[主实现](solution.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/course-schedule/submissions/764025898/)已核对 55/55 个用例。运行时间 1 ms，击败 **86.41%**，内存 20 MB，击败 97.24%。 [查看同语言对比](../../官方判题.md)

每个数对 `[a, b]` 表示先完成 `b` 才能学习 `a`。判断是否存在完成所有课程的顺序，孤立课程也要计数。

## 逐步消去入度为零的课程

把依赖记为 `b → a`，入度表示还没完成的先修课数量。所有入度为零的点都能进入队列。每完成一门课，就沿它的出边把对应课程的入度减一，降为零时入队。

看 `[[2, 0], [2, 1], [3, 2]]`。课程 0 和 1 都能先学。只学完 0 时，2 还缺一门先修课。1 完成后才释放 2，再由 2 释放 3。

## 为什么成立

出队顺序一定满足所有先修约束。若队列耗尽但仍有剩余课程，每个剩余点至少有一个剩余前驱。任选一点逆着依赖走，在有限个点中必然重复，说明存在环。反过来，环上每个点都等待另一个环上前驱，无法成为第一个被消去的点。

## Python 3 实现

完整实现可直接在对应题目的 Python 3 编辑器中使用。

```python
from collections import deque


class Solution:
    def canFinish(self, numCourses: int, prerequisites: list[list[int]]) -> bool:
        graph = [[] for _ in range(numCourses)]
        indegree = [0] * numCourses
        for course, prerequisite in prerequisites:
            graph[prerequisite].append(course)
            indegree[course] += 1
        ready = deque(i for i, degree in enumerate(indegree) if degree == 0)
        completed = 0
        while ready:
            prerequisite = ready.popleft()
            completed += 1
            for course in graph[prerequisite]:
                indegree[course] -= 1
                if indegree[course] == 0:
                    ready.append(course)
        return completed == numCourses
```

时间复杂度为 `O(V + E)`，辅助空间为 `O(V + E)`。

`V` 为课程数，`E` 为依赖对数。建邻接表和入度表需要一次扫描，之后每个顶点至多出队一次，每条出边至多处理一次。若要求返回选课顺序，只要额外保存出队序列。

可对照[另一种写法](alternative.py)，用显式栈记录深度优先搜索路径。反向追踪先修课，遇到路径中的节点即可判环，时间与空间仍为 O(V + E)。 该版本的[官方记录](https://leetcode.cn/problems/course-schedule/submissions/764026513/)显示运行时间击败 53.78%，内存击败 37.27%。

## 对照实现 · 发现回边就结束检查

用三种状态区分未访问、仍在当前路径和已经完成的节点。显式栈保留各层尚未检查的边，遇到当前路径中的节点就证明有环。每条边至多检查一次，时间与辅助空间均为 O(V+E)。

```python
class Solution:
    def canFinish(self, numCourses: int, prerequisites: list[list[int]]) -> bool:
        graph = [[] for _ in range(numCourses)]
        for course, prerequisite in prerequisites:
            graph[course].append(prerequisite)

        # 0 为未访问，1 为当前路径，2 为已经完成检查。
        state = bytearray(numCourses)
        for start in range(numCourses):
            if state[start]:
                continue
            state[start] = 1
            stack = [(start, iter(graph[start]))]
            while stack:
                node, edges = stack[-1]
                for child in edges:
                    if state[child] == 1:
                        return False
                    if state[child] == 0:
                        state[child] = 1
                        stack.append((child, iter(graph[child])))
                        break
                else:
                    state[node] = 2
                    stack.pop()
        return True
```

## 边界与验证

只从课程 0 开始会漏掉其他连通分量里的环。测试使用传递闭包判断是否有点能回到自身，并覆盖 2,000 门课程的长链和闭环。

主实现已通过本地测试。力扣中国站官方通过。 [提交 764025898](https://leetcode.cn/problems/course-schedule/submissions/764025898/) 的运行时间击败 86.41%，内存击败 97.24%。 [查看验证记录](verification.json)

[回到题解目录](../../README.md) · [两种实现的本地对比](../../本地对比.md) · [复习相关原理](../../../04_树堆图高频考点.md#q-015)
