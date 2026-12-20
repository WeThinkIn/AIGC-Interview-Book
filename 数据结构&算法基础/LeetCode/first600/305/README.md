# 305. 岛屿数量 II

困难 · 算法 · [原题](https://leetcode.cn/problems/number-of-islands-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../304/README.md) · [下一题](../306/README.md)

依次把一些水格变为陆地，每次返回四向连通的岛屿数量。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0305.Number%20of%20Islands%20II/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 稀疏并查集合并新陆地的相邻岛屿

只给已经出现的陆地建立并查集。新增一个格子时先增加一个岛，再与相邻陆地中属于不同连通分量的节点合并。

### 为什么成立

新增陆地只可能通过它的四条相邻边改变连通性。每次合并两个不同的根恰好减少一个岛，重复接触同一岛不会重复扣减。

时间复杂度为 `O(kα(k)) 期望时间，k 为操作数`，辅助空间为 `O(k)`。

### 边界条件

重复添加同一格直接记录原计数。检查行列边界后才能使用展平编号。

### Python 3

```python
class Solution:
    def numIslands2(self, m, n, positions):
        parent = {}
        size = {}

        def find(x):
            while x != parent[x]:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        ans = []
        count = 0
        for i, j in positions:
            p = i * n + j
            if p not in parent:
                parent[p] = p
                size[p] = 1
                count += 1
                for x, y in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                    z = x * n + y
                    if 0 <= x < m and 0 <= y < n and z in parent:
                        a, b = find(p), find(z)
                        if a == b:
                            continue
                        if size[a] < size[b]:
                            a, b = b, a
                        parent[b] = a
                        size[a] += size[b]
                        count -= 1
            ans.append(count)
        return ans
```

## C++ 与 Java 的实现细节

水域编号的父节点为负一。首次加陆时新增一个集合，与四邻接陆地每成功合并一次就少一个岛，重复加陆保持不变。按大小合并并压缩路径，k 次操作耗时 O(mn+k·α(mn))，空间 O(mn)。

### C++

```cpp
class Solution {
public:
    vector<int> numIslands2(int m, int n, vector<vector<int>>& positions) {
        vector<int> p(m * n, -1), size(m * n), ans;
        int count = 0, d[] = {0, 1, 0, -1, 0};
        for (auto& cell : positions) {
            int r = cell[0], c = cell[1], id = r * n + c;
            if (p[id] == -1) {
                p[id] = id;
                size[id] = 1;
                count++;
                for (int k = 0; k < 4; k++) {
                    int i = r + d[k], j = c + d[k + 1];
                    if (i < 0 || i >= m || j < 0 || j >= n || p[i * n + j] == -1) continue;
                    int a = id, b = i * n + j;
                    while (p[a] != a) {
                        p[a] = p[p[a]];
                        a = p[a];
                    }
                    while (p[b] != b) {
                        p[b] = p[p[b]];
                        b = p[b];
                    }
                    if (a == b) continue;
                    if (size[a] < size[b]) {
                        int t = a;
                        a = b;
                        b = t;
                    }
                    p[b] = a;
                    size[a] += size[b];
                    count--;
                }
            }
            ans.push_back(count);
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public List<Integer> numIslands2(int m, int n, int[][] positions) {
        int[] p = new int[m * n], size = new int[m * n], d = {0, 1, 0, -1, 0};
        Arrays.fill(p, -1);
        int count = 0;
        List<Integer> ans = new ArrayList<>();
        for (int[] cell : positions) {
            int r = cell[0], c = cell[1], id = r * n + c;
            if (p[id] == -1) {
                p[id] = id;
                size[id] = 1;
                count++;
                for (int k = 0; k < 4; k++) {
                    int i = r + d[k], j = c + d[k + 1];
                    if (i < 0 || i >= m || j < 0 || j >= n || p[i * n + j] == -1) continue;
                    int a = id, b = i * n + j;
                    while (p[a] != a) {
                        p[a] = p[p[a]];
                        a = p[a];
                    }
                    while (p[b] != b) {
                        p[b] = p[p[b]];
                        b = p[b];
                    }
                    if (a == b) continue;
                    if (size[a] < size[b]) {
                        int t = a;
                        a = b;
                        b = t;
                    }
                    p[b] = a;
                    size[a] += size[b];
                    count--;
                }
            }
            ans.add(count);
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 120 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
