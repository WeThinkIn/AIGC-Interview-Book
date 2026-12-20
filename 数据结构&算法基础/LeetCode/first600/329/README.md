# 329. 矩阵中的最长递增路径

困难 · 算法 · [原题](https://leetcode.cn/problems/longest-increasing-path-in-a-matrix/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../328/README.md) · [下一题](../330/README.md)

沿上下左右严格递增地移动，求网格中的最长路径长度。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/longest-increasing-path-in-a-matrix/submissions/764040623/) | 139/139 | 172 ms | 9.13% | 20.1 MB | 92.15% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/longest-increasing-path-in-a-matrix/submissions/764145949/) | 139/139 | 71 ms | 99.68% | 19.9 MB | 99.19% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 从局部最大值开始逐层移除网格中的点

把每个格子指向更大的相邻格子，统计剩余出边数。从所有出度为零的位置开始，每轮移除这一层并更新较小邻居的出度。

### 为什么成立

沿边数值严格上升，所以图没有环。一个位置被移除的轮数恰好比所有更大邻居的最大轮数多一，正是从这里出发的最长路径长度。

时间复杂度为 `O(mn)`，辅助空间为 `O(mn)`。

### 边界条件

相等的格子不能互相转移。分层处理可避免长路径引发递归深度问题。

### Python 3 · 基础解

```python
class Solution:
    def longestIncreasingPath(self, matrix):
        m, n = len(matrix), len(matrix[0])
        degree = [[0] * n for _ in range(m)]
        layer = []

        def near(i, j):
            if i:
                yield i - 1, j
            if i + 1 < m:
                yield i + 1, j
            if j:
                yield i, j - 1
            if j + 1 < n:
                yield i, j + 1

        for i in range(m):
            for j in range(n):
                d = sum(matrix[u][v] > matrix[i][j] for u, v in near(i, j))
                degree[i][j] = d
                if d == 0:
                    layer.append((i, j))
        length = 0
        while layer:
            length += 1
            following = []
            for i, j in layer:
                for u, v in near(i, j):
                    if matrix[u][v] < matrix[i][j]:
                        degree[u][v] -= 1
                        if not degree[u][v]:
                            following.append((u, v))
            layer = following
        return length
```

## 铺平矩阵后逐层删除局部极大值

在非负矩阵外补一圈负数并按行展开，用一个字节记录每格有几个更大邻居。每一轮同时取出所有计数为零的格子，更新其较小邻居。

局部极大值能形成的最长递增路径长为一。一个位置要等到所有更大的邻居都出队才出队，所在轮次恰等于这些邻居轮次的最大值加一。

时间为 O(mn)，辅助空间为 O(mn)。哨兵计数始终为零，不会入队。增加一圈元素与展平数组可省去边界分支和重复生成邻居的开销。

### Python 3 · 对照解

```python
class Solution:
    def longestIncreasingPath(self, matrix):
        m, n = len(matrix), len(matrix[0])
        w = n + 2
        a = [-1] * w
        for row in matrix:
            a.append(-1)
            a.extend(row)
            a.append(-1)
        a.extend([-1] * w)
        out = bytearray(len(a))
        queue = []
        for base in range(w, (m + 1) * w, w):
            for i in range(base + 1, base + n + 1):
                x = a[i]
                d = (a[i - 1] > x) + (a[i + 1] > x) + (a[i - w] > x) + (a[i + w] > x)
                if d:
                    out[i] = d
                else:
                    queue.append(i)
        answer = 0
        while queue:
            nxt = []
            answer += 1
            for i in queue:
                x = a[i]
                for j in (i - 1, i + 1, i - w, i + w):
                    if a[j] < x and out[j]:
                        out[j] -= 1
                        if out[j] == 0:
                            nxt.append(j)
            queue = nxt
        return answer
```

## C++ 与 Java 的实现细节

把每个格子指向严格更大的四邻格。先移走没有更大邻居的格子，再按层释放前驱。每层消去最长路径的一步，层数即答案。时间和空间均为 O(mn)，避免深递归。

### C++

```cpp
class Solution {
public:
    int longestIncreasingPath(vector<vector<int>>& matrix) {
        int m = matrix.size(), n = matrix[0].size();
        vector<int> degree(m * n), q(m * n);
        int d[] = {-1, 0, 1, 0, -1};
        int head = 0, tail = 0, depth = 0;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                int id = i * n + j;
                for (int k = 0; k < 4; k++) {
                    int r = i + d[k], c = j + d[k + 1];
                    if (r >= 0 && r < m && c >= 0 && c < n && matrix[r][c] > matrix[i][j])
                        degree[id]++;
                }
                if (degree[id] == 0) q[tail++] = id;
            }
        while (head < tail) {
            int stop = tail;
            depth++;
            while (head < stop) {
                int id = q[head++], i = id / n, j = id % n;
                for (int k = 0; k < 4; k++) {
                    int r = i + d[k], c = j + d[k + 1];
                    if (r >= 0 && r < m && c >= 0 && c < n && matrix[r][c] < matrix[i][j] &&
                        --degree[r * n + c] == 0)
                        q[tail++] = r * n + c;
                }
            }
        }
        return depth;
    }
};
```

### Java

```java
class Solution {
    public int longestIncreasingPath(int[][] matrix) {
        int m = matrix.length, n = matrix[0].length;
        int[] degree = new int[m * n], q = new int[m * n];
        int d[] = {-1, 0, 1, 0, -1};
        int head = 0, tail = 0, depth = 0;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                int id = i * n + j;
                for (int k = 0; k < 4; k++) {
                    int r = i + d[k], c = j + d[k + 1];
                    if (r >= 0 && r < m && c >= 0 && c < n && matrix[r][c] > matrix[i][j])
                        degree[id]++;
                }
                if (degree[id] == 0) q[tail++] = id;
            }
        while (head < tail) {
            int stop = tail;
            depth++;
            while (head < stop) {
                int id = q[head++], i = id / n, j = id % n;
                for (int k = 0; k < 4; k++) {
                    int r = i + d[k], c = j + d[k + 1];
                    if (r >= 0 && r < m && c >= 0 && c < n && matrix[r][c] < matrix[i][j]
                        && --degree[r * n + c] == 0)
                        q[tail++] = r * n + c;
                }
            }
        }
        return depth;
    }
}
```

## 本地复核

基础解 通过 3 + 85 组、对照解 通过 3 + 85 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
