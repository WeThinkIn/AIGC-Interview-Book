# 310. 最小高度树

中等 · 算法 · [原题](https://leetcode.cn/problems/minimum-height-trees/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../309/README.md) · [下一题](../311/README.md)

在无向树中找出所有能使树高最小的根。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/minimum-height-trees/submissions/764044177/) | 71/71 | 34 ms | 96.09% | 27 MB | 94.46% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 同步剥去最外层叶子

从度为一的节点开始，成批移除叶子，更新相邻点的度数，把新产生的叶子留给下一轮。最后只剩一个或两个节点。

### 为什么成立

当节点数大于二时，叶子的最远距离比相邻内部点更长。同步删掉所有叶子后，每个内部点的最远距离都恰好减少一，最小者不变。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

每轮必须整体删除当前叶子。只有一个节点的树度数为零，需要单独返回。

### Python 3

```python
class Solution:
    def findMinHeightTrees(self, n, edges):
        if n <= 2:
            return list(range(n))
        adj = [[] for _ in range(n)]
        degree = [0] * n
        for a, b in edges:
            adj[a].append(b)
            adj[b].append(a)
            degree[a] += 1
            degree[b] += 1
        leaves = [i for i, d in enumerate(degree) if d == 1]
        while n > 2:
            n -= len(leaves)
            nxt = []
            for leaf in leaves:
                for v in adj[leaf]:
                    degree[v] -= 1
                    if degree[v] == 1:
                        nxt.append(v)
            leaves = nxt
        return leaves
```

## C++ 与 Java 的实现细节

同步删去所有叶子直到仅剩一个或两个中心。每个节点用邻居编号的异或和记录剩余邻居，度数变为一时就能直接恢复唯一邻居。时间和空间 O(n)。

### C++

```cpp
class Solution {
public:
    vector<int> findMinHeightTrees(int n, vector<vector<int>>& edges) {
        if (n <= 2) return n == 1 ? vector<int>{0} : vector<int>{0, 1};
        vector<int> deg(n), link(n), q(n);
        int head = 0, tail = 0;
        for (auto& e : edges) {
            int a = e[0], b = e[1];
            deg[a]++;
            deg[b]++;
            link[a] ^= b;
            link[b] ^= a;
        }
        for (int i = 0; i < n; i++)
            if (deg[i] == 1) q[tail++] = i;
        while (n > 2) {
            int end = tail;
            n -= end - head;
            while (head < end) {
                int u = q[head++], v = link[u];
                link[v] ^= u;
                if (--deg[v] == 1) q[tail++] = v;
            }
        }
        return vector<int>(q.begin() + head, q.begin() + tail);
    }
};
```

### Java

```java
class Solution {
    public List<Integer> findMinHeightTrees(int n, int[][] edges) {
        if (n == 1) return Collections.singletonList(0);
        int[] deg = new int[n], link = new int[n], q = new int[n];
        int head = 0, tail = 0;
        for (int[] e : edges) {
            int a = e[0], b = e[1];
            deg[a]++;
            deg[b]++;
            link[a] ^= b;
            link[b] ^= a;
        }
        for (int i = 0; i < n; i++)
            if (deg[i] == 1) q[tail++] = i;
        while (n > 2) {
            int end = tail;
            n -= end - head;
            while (head < end) {
                int u = q[head++], v = link[u];
                link[v] ^= u;
                if (--deg[v] == 1) q[tail++] = v;
            }
        }
        List<Integer> ans = new ArrayList<>();
        while (head < tail)
            ans.add(q[head++]);
        return ans;
    }
}
```

## 本地复核

Python 3 通过 2 + 75 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
