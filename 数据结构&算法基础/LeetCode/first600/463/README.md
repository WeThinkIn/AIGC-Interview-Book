# 463. 岛屿的周长

简单 · 算法 · [原题](https://leetcode.cn/problems/island-perimeter/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../462/README.md) · [下一题](../464/README.md)

给定由陆地与水组成的格子地图，求岛屿的周长。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/island-perimeter/submissions/764050844/) | 5834/5834 | 24 ms | 92.26% | 19.2 MB | 84.51% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 每条相邻公共边扣除两次

遇到陆地先计入单位方格的四条边，再检查左侧和上方的陆地，每发现一处相邻就减去二。

### 为什么成立

两块陆地的共享边在四边总和中被两次计入，实际周长中不应出现。只检查左、上两个方向恰好枚举每对相邻陆地一次。

时间复杂度为 `O(mn)`，辅助空间为 `O(1)`。

### 边界条件

图外视为水，边缘陆地的外边需要保留。斜对角相邻不共享边。

### Python 3

```python
class Solution:
    def islandPerimeter(self, grid):
        perimeter = 0
        for i, row in enumerate(grid):
            for j, x in enumerate(row):
                if x:
                    perimeter += 4
                    if i and grid[i - 1][j]:
                        perimeter -= 2
                    if j and row[j - 1]:
                        perimeter -= 2
        return perimeter
```

## C++ 与 Java 的实现细节

每块陆地贡献四条边，每对相邻陆地扣掉两条内部边。只检查上方和左方即可保证每对只处理一次。时间 O(mn)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int islandPerimeter(vector<vector<int>>& grid) {
        int ans = 0;
        for (int i = 0; i < grid.size(); i++)
            for (int j = 0; j < grid[0].size(); j++)
                if (grid[i][j] == 1) {
                    ans += 4;
                    if (i > 0) ans -= 2 * grid[i - 1][j];
                    if (j > 0) ans -= 2 * grid[i][j - 1];
                }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int islandPerimeter(int[][] grid) {
        int ans = 0;
        for (int i = 0; i < grid.length; i++)
            for (int j = 0; j < grid[0].length; j++)
                if (grid[i][j] == 1) {
                    ans += 4;
                    if (i > 0) ans -= 2 * grid[i - 1][j];
                    if (j > 0) ans -= 2 * grid[i][j - 1];
                }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 3 + 65 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
