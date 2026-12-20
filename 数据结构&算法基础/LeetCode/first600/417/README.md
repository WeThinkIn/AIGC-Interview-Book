# 417. 太平洋大西洋水流问题

中等 · 算法 · [原题](https://leetcode.cn/problems/pacific-atlantic-water-flow/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../416/README.md) · [下一题](../418/README.md)

找出水能沿不升高的路径流向两片海洋的所有格子。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/pacific-atlantic-water-flow/submissions/764048654/) | 114/114 | 22 ms | 90.02% | 20.3 MB | 95.51% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 从两组海岸逆着水流搜索

分别以左上两条边和右下两条边为起点，沿高度不低于当前格的邻居反向搜索，最后求两个可达集合的交集。

### 为什么成立

任意向低处或等高处流动的路径反过来都会满足高度不下降。故每次搜索得到的正好是能流到对应海洋的格子。

时间复杂度为 `O(mn)`，辅助空间为 `O(mn)`。

### 边界条件

等高平台可以互通，需要在入栈时去重。单行或单列也可能同时靠近两片海洋。

### Python 3

```python
class Solution:
    def pacificAtlantic(self, heights):
        m, n = len(heights), len(heights[0])

        def reach(stack):
            seen = set(stack)
            while stack:
                i, j = stack.pop()
                for x, y in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                    if (
                        0 <= x < m
                        and 0 <= y < n
                        and (x, y) not in seen
                        and heights[x][y] >= heights[i][j]
                    ):
                        seen.add((x, y))
                        stack.append((x, y))
            return seen

        a = reach([(0, j) for j in range(n)] + [(i, 0) for i in range(1, m)])
        b = reach([(m - 1, j) for j in range(n)] + [(i, n - 1) for i in range(m - 1)])
        return [[x, y] for x, y in a & b]
```

## C++ 与 Java 的实现细节

从两侧海岸各做一次逆向多源搜索，沿不降低的方向前进。每个格子用两位分别保存到达两片海域的可行性，两个标志同时出现才输出。时间和空间 O(mn)。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> pacificAtlantic(vector<vector<int>>& heights) {
        int m = heights.size(), n = heights[0].size();
        vector<int> mark(m * n), q(m * n);
        int d[] = {0, 1, 0, -1, 0};
        for (int bit : {1, 2}) {
            int head = 0, tail = 0;
            for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++)
                    if (bit == 1 ? i == 0 || j == 0 : i == m - 1 || j == n - 1) {
                        mark[i * n + j] |= bit;
                        q[tail++] = i * n + j;
                    }
            while (head < tail) {
                int v = q[head++], r = v / n, c = v % n;
                for (int k = 0; k < 4; k++) {
                    int i = r + d[k], j = c + d[k + 1];
                    if (i >= 0 && i < m && j >= 0 && j < n && !(mark[i * n + j] & bit) &&
                        heights[i][j] >= heights[r][c]) {
                        mark[i * n + j] |= bit;
                        q[tail++] = i * n + j;
                    }
                }
            }
        }
        vector<vector<int>> ans;
        for (int k = 0; k < m * n; k++)
            if (mark[k] == 3) ans.push_back({k / n, k % n});
        return ans;
    }
};
```

### Java

```java
class Solution {
    public List<List<Integer>> pacificAtlantic(int[][] heights) {
        int m = heights.length, n = heights[0].length;
        int[] mark = new int[m * n], q = new int[m * n], d = {0, 1, 0, -1, 0};
        for (int bit = 1; bit <= 2; bit++) {
            int head = 0, tail = 0;
            for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++)
                    if (bit == 1 ? i == 0 || j == 0 : i == m - 1 || j == n - 1) {
                        mark[i * n + j] |= bit;
                        q[tail++] = i * n + j;
                    }
            while (head < tail) {
                int v = q[head++], r = v / n, c = v % n;
                for (int k = 0; k < 4; k++) {
                    int i = r + d[k], j = c + d[k + 1];
                    if (i >= 0 && i < m && j >= 0 && j < n && (mark[i * n + j] & bit) == 0
                        && heights[i][j] >= heights[r][c]) {
                        mark[i * n + j] |= bit;
                        q[tail++] = i * n + j;
                    }
                }
            }
        }
        List<List<Integer>> ans = new ArrayList<>();
        for (int k = 0; k < m * n; k++)
            if (mark[k] == 3) ans.add(Arrays.asList(k / n, k % n));
        return ans;
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
