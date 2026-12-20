# 323. 无向图中连通分量的数目

中等 · 算法 · [原题](https://leetcode.cn/problems/number-of-connected-components-in-an-undirected-graph/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../322/README.md) · [下一题](../324/README.md)

计算给定无向图的连通分量数。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0323.Number%20of%20Connected%20Components%20in%20an%20Undirected%20Graph/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 用并查集累计成功合并的次数

每个顶点初始单独成组。读入一条边时查找两个端点所在的根，若不同则合并并减少一个分量。

### 为什么成立

边只可能把原本不同的两个连通分量连为一个。对同一分量内部的边不重复减数，就能得到完整图的分量数。

时间复杂度为 `O(n+mα(n))`，辅助空间为 `O(n)`。

### 边界条件

孤立点一直保留一个分量。按规模合并并在查询时压缩路径。

### Python 3

```python
class Solution:
    def countComponents(self, n, edges):
        parent = list(range(n))
        sizes = [1] * n

        def find(i):
            while i != parent[i]:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for x, y in edges:
            a, b = find(x), find(y)
            if a != b:
                if sizes[a] < sizes[b]:
                    a, b = b, a
                parent[b] = a
                sizes[a] += sizes[b]
                n -= 1
        return n
```

## C++ 与 Java 的实现细节

每当两个端点来自不同集合就合并一次，并把分量数减一。重复边不会影响答案。并查集用负数编码集合大小，小树合并到大树。时间 O(n+E log n)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    int countComponents(int n, vector<vector<int>>& edges) {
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
        return count;
    }
};
```

### Java

```java
class Solution {
    public int countComponents(int n, int[][] edges) {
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
        return count;
    }
}
```

## 本地复核

Python 3 通过 1099 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
