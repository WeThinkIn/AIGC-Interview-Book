# 317. 离建筑物最近的距离

困难 · 算法 · [原题](https://leetcode.cn/problems/shortest-distance-from-all-buildings/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../316/README.md) · [下一题](../318/README.md)

在带障碍和建筑的网格中找一块空地，最小化走到所有建筑的距离之和。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0317.Shortest%20Distance%20from%20All%20Buildings/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 从每栋楼广搜，只扩展此前都能到达的空地

从各栋建筑分别进行广搜，按格子记录累计距离和已覆盖的建筑数。第 k 次搜索只进入此前全部搜索都能达到的空地，并更新候选最小值。

### 为什么成立

空地之间可双向行走。同一空地连通分量如果有一格能从某栋楼到达，其他格也都能到达。因此筛去之前不可达的格子不会切断任何有效路径。

时间复杂度为 `O(Bmn)，B 为建筑数`，辅助空间为 `O(mn)`。

### 边界条件

建筑只能作出发点，不能穿过。某一轮再也没有共同空地时立即返回负一。

### Python 3

```python
class Solution:
    def shortestDistance(self, grid):
        m, n = len(grid), len(grid[0])
        total = [[0] * n for _ in grid]
        reach = [[0] * n for _ in grid]
        done = 0
        best = -1
        for i, row in enumerate(grid):
            for j, cell in enumerate(row):
                if cell != 1:
                    continue
                best = -1
                q = [(i, j, 0)]
                for x, y, d in q:
                    for a, b in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                        if (
                            0 <= a < m
                            and 0 <= b < n
                            and grid[a][b] == 0
                            and reach[a][b] == done
                        ):
                            reach[a][b] += 1
                            total[a][b] += d + 1
                            if best < 0 or total[a][b] < best:
                                best = total[a][b]
                            q.append((a, b, d + 1))
                if best < 0:
                    return -1
                done += 1
        return best
```

## C++ 与 Java 的实现细节

从每栋楼分别做广度优先搜索。把空地值改为负的已到达楼数，下一轮只进入此前所有楼都能到达的连通区域。每次将最短距离加入累计表，没有公共空地时提前结束。B 栋楼下时间 O(Bmn+mn)，空间 O(mn)，会改写网格。

### C++

```cpp
class Solution {
public:
    int shortestDistance(vector<vector<int>>& grid) {
        int m = grid.size(), n = grid[0].size(), stamp = 0, best = -1;
        vector<int> q(m * n), sum(m * n);
        int d[] = {0, 1, 0, -1, 0};
        for (int r = 0; r < m; r++)
            for (int c = 0; c < n; c++)
                if (grid[r][c] == 1) {
                    int head = 0, tail = 0, steps = 0;
                    q[tail++] = r * n + c;
                    best = -1;
                    while (head < tail) {
                        int end = tail;
                        steps++;
                        while (head < end) {
                            int p = q[head++];
                            for (int k = 0; k < 4; k++) {
                                int i = p / n + d[k], j = p % n + d[k + 1];
                                if (i < 0 || i >= m || j < 0 || j >= n || grid[i][j] != stamp)
                                    continue;
                                grid[i][j]--;
                                int v = i * n + j;
                                q[tail++] = v;
                                sum[v] += steps;
                                if (best < 0 || sum[v] < best) best = sum[v];
                            }
                        }
                    }
                    if (best == -1) return -1;
                    stamp--;
                }
        return best;
    }
};
```

### Java

```java
class Solution {
    public int shortestDistance(int[][] grid) {
        int m = grid.length, n = grid[0].length, stamp = 0, best = -1;
        int[] q = new int[m * n], sum = new int[m * n];
        int d[] = {0, 1, 0, -1, 0};
        for (int r = 0; r < m; r++)
            for (int c = 0; c < n; c++)
                if (grid[r][c] == 1) {
                    int head = 0, tail = 0, steps = 0;
                    q[tail++] = r * n + c;
                    best = -1;
                    while (head < tail) {
                        int end = tail;
                        steps++;
                        while (head < end) {
                            int p = q[head++];
                            for (int k = 0; k < 4; k++) {
                                int i = p / n + d[k], j = p % n + d[k + 1];
                                if (i < 0 || i >= m || j < 0 || j >= n || grid[i][j] != stamp)
                                    continue;
                                grid[i][j]--;
                                int v = i * n + j;
                                q[tail++] = v;
                                sum[v] += steps;
                                if (best < 0 || sum[v] < best) best = sum[v];
                            }
                        }
                    }
                    if (best == -1) return -1;
                    stamp--;
                }
        return best;
    }
}
```

## 本地复核

Python 3 通过 100 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
