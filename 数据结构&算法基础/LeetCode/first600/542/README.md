# 542. 01 矩阵

中等 · 算法 · [原题](https://leetcode.cn/problems/01-matrix/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../541/README.md) · [下一题](../543/README.md)

给定零一矩阵，求各格到最近零格的最少四邻移动次数。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/01-matrix/submissions/764054409/) | 50/50 | 110 ms | 51.87% | 22 MB | 46.68% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/01-matrix/submissions/764161298/) | 50/50 | 31 ms | 100.00% | 21.1 MB | 91.44% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 所有零格同时作为搜索起点

把所有零格的距离置为零并全部入队。其他位置初始为 −1，表示尚未访问。逐个扩展队首，首次发现邻居时写入当前距离加一。

### 为什么成立

每条边长度为一，所有源点同时入队使队列按到最近源点的距离递增。格子首次被访问时，任何更短路径的前驱都应已被处理。

时间复杂度为 `O(mn)`，辅助空间为 `O(mn)`。

### 边界条件

只有一个零且它位于角落时，最远格的距离是 m+n−2。初始值不能用零，否则无法区分源点和未访问格。

### Python 3 · 基础解

```python
from collections import deque


class Solution:
    def updateMatrix(self, mat: list[list[int]]) -> list[list[int]]:
        rows, cols = len(mat), len(mat[0])
        dist = [[-1] * cols for _ in mat]
        queue = deque()
        for i, row in enumerate(mat):
            for j, x in enumerate(row):
                if x == 0:
                    dist[i][j] = 0
                    queue.append((i, j))
        while queue:
            r, c = queue.popleft()
            for i, j in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= i < rows and 0 <= j < cols and dist[i][j] == -1:
                    dist[i][j] = dist[r][c] + 1
                    queue.append((i, j))
        return dist
```

## 正反两趟扫描传播最近零的距离

第一遍从左上向右下，用上方和左侧距离更新。第二遍反向扫描，再用下方和右侧距离改进，不维护额外的广搜队列。

没有障碍时到任何零都有一条最短路径可由先向右或向下、再向左或向上的两段组成。两趟扫描依次传播这两段上的距离，每次转移又对应真实相邻边。

时间为 O(mn)，辅助空间为 O(1)，不计输出矩阵。零格距离不变。非零格的最小距离是一，第二趟中已为一的位置无需再更新。

### Python 3 · 对照解

```python
class Solution:
    def updateMatrix(self, mat):
        m, n = len(mat), len(mat[0])
        inf = m + n
        dist = [[0] * n for _ in range(m)]
        for i, row in enumerate(mat):
            for j, x in enumerate(row):
                if x:
                    a = dist[i - 1][j] if i else inf
                    b = dist[i][j - 1] if j else inf
                    dist[i][j] = min(a, b) + 1
        for i in range(m - 1, -1, -1):
            row = dist[i]
            for j in range(n - 1, -1, -1):
                if row[j] > 1:
                    if i + 1 < m and dist[i + 1][j] + 1 < row[j]:
                        row[j] = dist[i + 1][j] + 1
                    if j + 1 < n and row[j + 1] + 1 < row[j]:
                        row[j] = row[j + 1] + 1
        return dist
```

## C++ 与 Java 的实现细节

第一次从左上角向右下角扫描，结合左方和上方的距离。第二次反向扫描，补入右方和下方的距离。没有障碍物时曼哈顿最短路可以按这两次扫描覆盖。时间 O(mn)，复用输入矩阵作为输出。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> updateMatrix(vector<vector<int>>& mat) {
        int m = mat.size(), n = mat[0].size(), inf = m + n;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                if (mat[i][j] != 0)
                    mat[i][j] = 1 + min(i > 0 ? mat[i - 1][j] : inf, j > 0 ? mat[i][j - 1] : inf);
        for (int i = m - 1; i >= 0; i--)
            for (int j = n - 1; j >= 0; j--)
                mat[i][j] = min(mat[i][j], 1 + min(i + 1 < m ? mat[i + 1][j] : inf,
                                                   j + 1 < n ? mat[i][j + 1] : inf));
        return mat;
    }
};
```

### Java

```java
class Solution {
    public int[][] updateMatrix(int[][] mat) {
        int m = mat.length, n = mat[0].length, inf = m + n;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                if (mat[i][j] != 0)
                    mat[i][j] =
                        1 + Math.min(i > 0 ? mat[i - 1][j] : inf, j > 0 ? mat[i][j - 1] : inf);
        for (int i = m - 1; i >= 0; i--)
            for (int j = n - 1; j >= 0; j--)
                mat[i][j] = Math.min(mat[i][j],
                    1 + Math.min(i + 1 < m ? mat[i + 1][j] : inf, j + 1 < n ? mat[i][j + 1] : inf));
        return mat;
    }
}
```

## 本地复核

基础解 通过 2 + 150 组、对照解 通过 2 + 150 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
