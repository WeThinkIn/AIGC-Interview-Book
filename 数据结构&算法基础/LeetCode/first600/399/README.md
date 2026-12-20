# 399. 除法求值

中等 · 算法 · [原题](https://leetcode.cn/problems/evaluate-division/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../398/README.md) · [下一题](../400/README.md)

已知一批两变量之商，回答任意查询中的商，无法确定时返回负一。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/evaluate-division/submissions/764047692/) | 29/29 | 0 ms | 100.00% | 19.1 MB | 99.37% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用分量代表统一每个变量的相对取值

每个连通分量选一个代表变量，假设其值为一。根据已知比例沿图传播，把每个变量换算为相对代表的数值。

### 为什么成立

题目保证方程不矛盾。连通分量内所有相对值同时乘任意非零常数，商都不变，因而两个相对值直接相除就是答案。

时间复杂度为 `期望 O(V+E+Q)`，辅助空间为 `O(V+E)`。

### 边界条件

未出现过的变量即使与自己相除也无法确定。V 是变量数量，E 是已知方程数，Q 是查询数。

### Python 3

```python
from collections import defaultdict


class Solution:
    def calcEquation(self, equations, values, queries):
        graph = defaultdict(list)
        for (a, b), x in zip(equations, values):
            graph[a].append((b, x))
            graph[b].append((a, 1 / x))
        group = {}
        ratio = {}
        for start in graph:
            if start in group:
                continue
            group[start] = start
            ratio[start] = 1.0
            todo = [start]
            for u in todo:
                for v, w in graph[u]:
                    if v not in group:
                        group[v] = start
                        ratio[v] = ratio[u] / w
                        todo.append(v)
        return [
            ratio[a] / ratio[b] if a in group and group[a] == group.get(b) else -1.0
            for a, b in queries
        ]
```

## C++ 与 Java 的实现细节

带权并查集把权值定义为节点与父节点之比。压缩路径时连乘，合并时由给定等式反推两根之比。不在同一集合或变量未出现时返回负一。V 个变量、E 条等式、Q 次查询，按大小合并后期望时间 O((V+E+Q)·α(V))，空间 O(V)。

### C++

```cpp
class Solution {
public:
    vector<double> calcEquation(vector<vector<string>>& equations, vector<double>& values,
                                vector<vector<string>>& queries) {
        unordered_map<string, int> ids;
        for (auto& e : equations)
            for (auto& x : e)
                ids.emplace(x, ids.size());
        int n = ids.size();
        vector<int> parent(n), size(n, 1);
        iota(parent.begin(), parent.end(), 0);
        vector<double> weight(n, 1);
        auto find = [&](auto&& self, int x) -> int {
            int p = parent[x];
            if (x != p) {
                parent[x] = self(self, p);
                weight[x] *= weight[p];
            }
            return parent[x];
        };
        for (int i = 0; i < equations.size(); i++) {
            int x = ids[equations[i][0]], y = ids[equations[i][1]];
            int a = find(find, x), b = find(find, y);
            if (a == b) continue;
            double r = values[i] * weight[y] / weight[x];
            if (size[a] > size[b]) {
                swap(a, b);
                r = 1 / r;
            }
            parent[a] = b;
            weight[a] = r;
            size[b] += size[a];
        }
        vector<double> out;
        for (auto& q : queries) {
            auto x = ids.find(q[0]), y = ids.find(q[1]);
            if (x == ids.end() || y == ids.end() || find(find, x->second) != find(find, y->second))
                out.push_back(-1);
            else
                out.push_back(weight[x->second] / weight[y->second]);
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    private static class Node {
        Node parent = this;
        int size = 1;
        double w = 1;
    }
    private Node find(Node x) {
        if (x.parent != x) {
            Node p = x.parent;
            x.parent = find(p);
            x.w *= p.w;
        }
        return x.parent;
    }
    public double[] calcEquation(
        List<List<String>> equations, double[] values, List<List<String>> queries) {
        Map<String, Node> nodes = new HashMap<>();
        for (int i = 0; i < values.length; i++) {
            var e = equations.get(i);
            Node x = nodes.computeIfAbsent(e.get(0), v -> new Node()),
                 y = nodes.computeIfAbsent(e.get(1), v -> new Node());
            Node a = find(x), b = find(y);
            if (a == b) continue;
            double ratio = values[i] * y.w / x.w;
            if (a.size > b.size) {
                Node t = a;
                a = b;
                b = t;
                ratio = 1 / ratio;
            }
            a.parent = b;
            a.w = ratio;
            b.size += a.size;
        }
        double[] ans = new double[queries.size()];
        int i = 0;
        for (var q : queries) {
            Node x = nodes.get(q.get(0)), y = nodes.get(q.get(1));
            ans[i++] = (x == null || y == null || find(x) != find(y)) ? -1 : x.w / y.w;
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 3 + 85 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
