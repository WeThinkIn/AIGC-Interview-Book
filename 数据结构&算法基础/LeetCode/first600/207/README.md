# 207. 课程表

中等 · 算法 · [原题](https://leetcode.cn/problems/course-schedule/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../206/README.md) · [下一题](../208/README.md)

每个数对 [a, b] 表示先完成 b 才能学习 a。判断是否存在完成所有课程的顺序，孤立课程也要计数。

Python 3 推荐先看[基础解](main.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/course-schedule/submissions/764025898/) | 55/55 | 1 ms | 86.41% | 20 MB | 97.24% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/course-schedule/submissions/764026513/) | 55/55 | 4 ms | 53.78% | 20.4 MB | 37.27% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/course-schedule/submissions/764166148/) | 55/55 | 5 ms | 56.02% | 18.5 MB | 96.59% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/course-schedule/submissions/764166207/) | 55/55 | 2 ms | 99.95% | 45.6 MB | 98.97% |

</div>

## 逐步消去入度为零的课程

把依赖记为 b → a，入度表示还没完成的先修课数量。所有入度为零的点都能进入队列。每完成一门课，就沿它的出边把对应课程的入度减一，降为零时入队。

看 [[2, 0], [2, 1], [3, 2]]。课程 0 和 1 都能先学。只学完 0 时，2 还缺一门先修课。1 完成后才释放 2，再由 2 释放 3。

### 为什么成立

出队顺序一定满足所有先修约束。若队列耗尽但仍有剩余课程，每个剩余点至少有一个剩余前驱。任选一点逆着依赖走，在有限个点中必然重复，说明存在环。反过来，环上每个点都等待另一个环上前驱，无法成为第一个被消去的点。

时间复杂度为 `O(V + E)`，辅助空间为 `O(V + E)`。

V 为课程数，E 为依赖对数。建邻接表和入度表需要一次扫描，之后每个顶点至多出队一次，每条出边至多处理一次。若要求返回选课顺序，只要额外保存出队序列。

### 边界条件

只从课程 0 开始会漏掉其他连通分量里的环。测试使用传递闭包判断是否有点能回到自身，并覆盖 2,000 门课程的长链和闭环。

### Python 3 · 基础解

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

## 发现回边就结束检查

用三种状态区分未访问、仍在当前路径和已经完成的节点。显式栈保留各层尚未检查的边，遇到当前路径中的节点就证明有环。每条边至多检查一次，时间与辅助空间均为 O(V+E)。

### Python 3 · 对照解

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

## C++ 与 Java 的实现细节

先修课指向后续课，只有剩余入度为零的课才能入队。C++ 使用邻接表，Java 用整数数组链接同一出发点的边。时间和空间均为 O(V+E)。

### C++

```cpp
class Solution {
public:
    bool canFinish(int numCourses, vector<vector<int>>& prerequisites) {
        vector<vector<int>> edges(numCourses);
        vector<int> degree(numCourses);
        for (auto& e : prerequisites) {
            edges[e[1]].push_back(e[0]);
            degree[e[0]]++;
        }
        vector<int> order;
        order.reserve(numCourses);
        for (int i = 0; i < numCourses; i++)
            if (!degree[i]) order.push_back(i);
        for (int i = 0; i < order.size(); i++)
            for (int v : edges[order[i]])
                if (--degree[v] == 0) order.push_back(v);
        return order.size() == numCourses;
    }
};
```

### Java

```java
class Solution {
    public boolean canFinish(int numCourses, int[][] prerequisites) {
        int[] degree = new int[numCourses], head = new int[numCourses],
              next = new int[prerequisites.length], queue = new int[numCourses];
        Arrays.fill(head, -1);
        for (int i = 0; i < prerequisites.length; i++) {
            int[] e = prerequisites[i];
            degree[e[0]]++;
            next[i] = head[e[1]];
            head[e[1]] = i;
        }
        int end = 0;
        for (int i = 0; i < numCourses; i++)
            if (degree[i] == 0)
                queue[end++] = i;
        for (int i = 0; i < end; i++)
            for (int e = head[queue[i]]; e >= 0; e = next[e]) {
                int v = prerequisites[e][0];
                if (--degree[v] == 0)
                    queue[end++] = v;
            }
        return end == numCourses;
    }
}
```

## 本地复核

基础解 通过 2 + 45 组、对照解 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
