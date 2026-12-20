# 207. 课程表

Hot 100 · 第 53 题 · 图论

中等 · 算法 · [原题](https://leetcode.cn/problems/course-schedule/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../994/README.md) · [下一题](../208/README.md)

根据课程之间的先修关系，判断能否修完全部课程。没有先修课的课程也算在内。

**数据范围与要求**　课程数为 1 到 2,000，编号从 0 开始。先修关系至多 5,000 条且不重复。给定一对 [a,b] 时，必须先修 b，再修 a。

Python 3 本次推荐[基础解](main.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[对照解](alternative.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[基础解](Solution.java)。与内存击败率最高的版本相比，时间击败率高 0.0004 个百分点，内存击败率低 0.19 个百分点。官网显示的耗时均为 2 ms，内存均为 45.6 MB，此处按击败率区分。表中同为 99.95% 的时间击败率，展开后为基础解 99.9525%、对照解 99.9521%。若优先内存，可看[对照解](Alternative.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/course-schedule/submissions/764025898/) | 55/55 | 1 ms | 86.41% | 20 MB | 97.24% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/course-schedule/submissions/764026513/) | 55/55 | 4 ms | 53.78% | 20.4 MB | 37.27% |
| [Python 3 · 第三解](extended.py) | [官网通过](https://leetcode.cn/problems/course-schedule/submissions/764237606/) | 55/55 | 7 ms | 28.74% | 20 MB | 92.26% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/course-schedule/submissions/764166148/) | 55/55 | 5 ms | 56.02% | 18.5 MB | 96.59% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/course-schedule/submissions/764228359/) | 55/55 | 0 ms | 100.00% | 17.6 MB | 98.20% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/course-schedule/submissions/764166207/) | 55/55 | 2 ms | 99.95% | 45.6 MB | 98.97% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/course-schedule/submissions/764228424/) | 55/55 | 2 ms | 99.95% | 45.6 MB | 99.17% |

</div>

## 逐步消去入度为零的课程

把依赖记为 b → a，入度表示还没完成的先修课数量。所有入度为零的点都能进入队列。每完成一门课，就沿它的出边把对应课程的入度减一，降为零时入队。

看 [[2, 0], [2, 1], [3, 2]]。课程 0 和 1 都能先学。只学完 0 时，2 还缺一门先修课。1 完成后才释放 2，再由 2 释放 3。

### 手推一例

输入为 `numCourses = 4`，`prerequisites = [[1,0],[2,1],[1,2],[3,0]]`。

输出 `false`。

课程 0 可以先修，随后课程 3 也能完成。课程 1 和 2 互相依赖，两者入度始终大于零。只完成两门就没有候选课程，课程表不可行。

### 为什么成立

出队顺序一定满足所有先修约束。若队列耗尽但仍有剩余课程，每个剩余点至少有一个剩余前驱。任选一点逆着依赖走，在有限个点中必然重复，说明存在环。反过来，环上每个点都等待另一个环上前驱，无法成为第一个被消去的点。

时间复杂度为 `O(V + E)`，辅助空间为 `O(V + E)`。

V 为课程数，E 为依赖对数。建邻接表和入度表需要一次扫描，之后每个顶点至多出队一次，每条出边至多处理一次。若要求返回选课顺序，只要额外保存出队序列。

### 边界条件

只从课程 0 开始会漏掉其他连通分量里的环。测试使用传递闭包判断是否有点能回到自身，并覆盖 2,000 门课程的长链和闭环。

### 如何选解法

把每条先修关系建成从先修课到后续课的有向边。普通邻接表便于追加，紧凑邻接表则用连续区间保存同一门课的所有后继，适合建好后反复顺序读取。两种表示的遍历时间都为 O(V+E)，后者建表前要先数各顶点的出度。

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

## Python 3 · 只为有先修关系的课程建图

没有任何先修关系的课程不会参与环，也不必入队。用字典保存实际拥有后继的课程，用另一张表只记录仍有先修课的课程。从有后继而无需先修课的节点开始，逐条消去它们的出边。某课的未完成先修数降到零就删除这条计数，有后继时再入队。若最后还有计数未清零，沿未消除的先修边一直回溯必然遇到环。设 E 为关系数，哈希操作平均常数时间时期望总时间和辅助空间均为 O(E+1)，适用于课程很多、关系很少的输入。

### Python 3 · 第三解

```python
class Solution:
    def canFinish(self, numCourses, prerequisites):
        edges = {}
        pending = {}
        for course, requisite in prerequisites:
            if requisite in edges:
                edges[requisite].append(course)
            else:
                edges[requisite] = [course]
            pending[course] = pending.get(course, 0) + 1
        ready = [v for v in edges if v not in pending]
        while ready:
            for course in edges[ready.pop()]:
                n = pending[course] - 1
                if n:
                    pending[course] = n
                else:
                    del pending[course]
                    if course in edges:
                        ready.append(course)
        return not pending
```

## C++ 与 Java 的实现细节

先修课指向后续课，只有剩余入度为零的课才能入队。C++ 使用邻接表，Java 用整数数组链接同一出发点的边。时间和空间均为 O(V+E)。

### C++ · 基础解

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

## C++ · 把每门课的后继紧邻存放

先统计每个顶点出边数量，求前缀和确定各顶点邻接区间。所有边写入一块连续数组，随后只按区间遍历邻居，并在入度降到零时加入队列。若出队数等于课程数则不存在环。时间和辅助空间均为 O(V+E)，减少小数组分配。

### C++ · 对照解

```cpp
class Solution {
public:
    bool canFinish(int numCourses, vector<vector<int>>& prerequisites) {
        vector<int> offsets(numCourses + 1), indegree(numCourses), edges(prerequisites.size());
        for (const auto& r : prerequisites) {
            ++offsets[r[1] + 1];
            ++indegree[r[0]];
        }
        partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        auto next = offsets;
        for (const auto& r : prerequisites)
            edges[next[r[1]]++] = r[0];
        vector<int> q(numCourses);
        int a = 0, b = 0;
        for (int i = 0; i < numCourses; i++)
            if (!indegree[i]) q[b++] = i;
        while (a < b) {
            int u = q[a++];
            for (int j = offsets[u]; j < offsets[u + 1]; j++) {
                int v = edges[j];
                if (--indegree[v] == 0) q[b++] = v;
            }
        }
        return b == numCourses;
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 使用紧凑邻接表遍历课程边

每条边在数组中记录终点和同一个起点的下一条边。用课程编号直接索引首条边，随后顺序取出所有零入度课程。每个顶点至多入队一次，每条边只更新一次入度，时间及辅助空间均为 O(V+E)。

### Java · 对照解

```java
class Solution {
    public boolean canFinish(int numCourses, int[][] prerequisites) {
        int m = prerequisites.length;
        int[] start = new int[numCourses], next = new int[m], degree = new int[numCourses],
              q = new int[numCourses];
        Arrays.fill(start, -1);
        for (int i = 0; i < m; i++) {
            int x = prerequisites[i][0], y = prerequisites[i][1];
            next[i] = start[y];
            start[y] = i;
            degree[x]++;
        }
        int front = 0, back = 0;
        for (int i = 0; i < numCourses; i++)
            if (degree[i] == 0) q[back++] = i;
        while (front < back) {
            for (int i = start[q[front++]]; i != -1; i = next[i]) {
                int v = prerequisites[i][0];
                if (--degree[v] == 0) q[back++] = v;
            }
        }
        return back == numCourses;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、Python 3 · 第三解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 66,066 组输入用于[专项测试](../check_small.py)。在 Hot 100 目录运行 `python3 -B check_small.py --only 207` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
