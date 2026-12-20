# 261. 以图判树

中等 · 算法 · [原题](https://leetcode.cn/problems/graph-valid-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../260/README.md) · [下一题](../262/README.md)

判断给定的无向图是否恰好构成一棵树。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0261.Graph%20Valid%20Tree/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 边数检查配合一次连通遍历

先检查边数是否为节点数减一。通过后从零号点遍历，核对是否覆盖所有节点。

### 为什么成立

任意连通图都包含一棵有 n 减一条边的生成树。若图本身恰好只有这些边，就没有额外边形成环。

时间复杂度为 `O(n+m)`，辅助空间为 `O(n+m)`。

### 边界条件

仅检查边数不足以排除一个连通分量有环、另一个分量孤立的情况。单节点无边是树。

### Python 3

```python
class Solution:
    def validTree(self, n, edges):
        if len(edges) != n - 1:
            return False
        g = [[] for _ in range(n)]
        for u, v in edges:
            g[u].append(v)
            g[v].append(u)
        seen = {0}
        q = [0]
        for u in q:
            for v in g[u]:
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        return len(q) == n
```

## C++ 与 Java 的实现细节

树必须有 n−1 条边，再核实所有顶点连通，两个条件联合保证无环。并查集用负数编码集合大小，小树合并到大树。时间 O(n+E log n)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    bool validTree(int n, vector<vector<int>>& edges) {
        if (edges.size() != n - 1) return false;
        vector<int> p(n, -1);
        int count = n;
        for (auto& e : edges) {
            int a = e[0], b = e[1];
            while (p[a] >= 0)
                a = p[a];
            while (p[b] >= 0)
                b = p[b];
            if (a == b) continue;
            if (p[a] > p[b]) {
                int t = a;
                a = b;
                b = t;
            }
            p[a] += p[b];
            p[b] = a;
            count--;
        }
        return count == 1;
    }
};
```

### Java

```java
class Solution {
    public boolean validTree(int n, int[][] edges) {
        if (edges.length != n - 1) return false;
        int[] p = new int[n];
        Arrays.fill(p, -1);
        int count = n;
        for (int[] e : edges) {
            int a = e[0], b = e[1];
            while (p[a] >= 0)
                a = p[a];
            while (p[b] >= 0)
                b = p[b];
            if (a == b) continue;
            if (p[a] > p[b]) {
                int t = a;
                a = b;
                b = t;
            }
            p[a] += p[b];
            p[b] = a;
            count--;
        }
        return count == 1;
    }
}
```

## 本地复核

Python 3 通过 1099 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
