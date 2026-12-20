# 210. 课程表 II

中等 · 算法 · [原题](https://leetcode.cn/problems/course-schedule-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../209/README.md) · [下一题](../211/README.md)

返回能完成所有课程的一种顺序，无解时返回空数组。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/course-schedule-ii/submissions/764039701/) | 48/48 | 3 ms | 68.51% | 19.9 MB | 99.41% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/course-schedule-ii/submissions/764158849/) | 48/48 | 2 ms | 75.52% | 20 MB | 94.85% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用已完成的课程释放后继的入度

从先修课向依赖它的课程连边。把所有入度为零的课程放入结果列表，依次处理并追加新解锁的课程。

### 为什么成立

每个入列的课程都已经满足全部先修条件。若未能处理所有课程，剩余图中每个节点都有未满足的依赖，沿前驱回溯必然遇到环。

时间复杂度为 `O(V+E)`，辅助空间为 `O(V+E)`。

### 边界条件

先修关系给出的第一项是后修课程。无任何依赖的课程也应出现在结果里。

### Python 3 · 基础解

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

## 沿依赖方向遍历，退出节点时生成顺序

每门课保存它依赖的课。显式栈先处理所有先修课，退出时把本课写入结果。用三种颜色区分未见、当前路径中和已完成。

若再次进入当前路径上的节点，依赖链成环。没有环时，退出某门课时其依赖都已完成，按照退出顺序即可学习。

时间为 O(n+m)，辅助空间为 O(n+m)。用按位取反保存退出标记，使编号为零的课程也有独立标记。已经完成的公共依赖只处理一次。

### Python 3 · 对照解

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

## C++ 与 Java 的实现细节

从先修课指向后续课，入度为零的课可以立即选。输出数组同时充当队列，每条边只在起点出队时删除一次。若仍有剩余课程，图中存在环。时间与空间均为 O(V+E)。

### C++

```cpp
class Solution {
public:
    vector<int> findOrder(int numCourses, vector<vector<int>>& prerequisites) {
        vector<vector<int>> after(numCourses);
        vector<int> in(numCourses), order;
        order.reserve(numCourses);
        for (auto& p : prerequisites) {
            after[p[1]].push_back(p[0]);
            ++in[p[0]];
        }
        for (int i = 0; i < numCourses; i++)
            if (!in[i]) order.push_back(i);
        for (int i = 0; i < order.size(); i++)
            for (int v : after[order[i]])
                if (!--in[v]) order.push_back(v);
        if (order.size() != numCourses) order.clear();
        return order;
    }
};
```

### Java

```java
class Solution {
    public int[] findOrder(int numCourses, int[][] prerequisites) {
        int[] in = new int[numCourses], order = new int[numCourses], size = new int[numCourses];
        for (int[] p : prerequisites) {
            in[p[0]]++;
            size[p[1]]++;
        }
        int[][] after = new int[numCourses][];
        int end = 0;
        for (int i = 0; i < numCourses; i++) {
            after[i] = new int[size[i]];
            if (in[i] == 0) order[end++] = i;
        }
        for (int[] p : prerequisites)
            after[p[1]][--size[p[1]]] = p[0];
        for (int i = 0; i < end; i++)
            for (int v : after[order[i]])
                if (--in[v] == 0) order[end++] = v;
        return end == numCourses ? order : new int[0];
    }
}
```

## 本地复核

基础解 通过 3 + 45 组、对照解 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
