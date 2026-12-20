# 64. 最小路径和

中等 · 算法 · [原题](https://leetcode.cn/problems/minimum-path-sum/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../63/README.md) · [下一题](../65/README.md)

从左上角出发，只能向右或向下，求到达右下角的最小路径和。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/minimum-path-sum/submissions/764030913/) | 66/66 | 8 ms | 68.61% | 20.9 MB | 86.15% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/minimum-path-sum/submissions/764032129/) | 66/66 | 5 ms | 96.14% | 21 MB | 84.16% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/minimum-path-sum/submissions/764170089/) | 66/66 | 0 ms | 100.00% | 14.8 MB | 100.00% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/minimum-path-sum/submissions/764170151/) | 66/66 | 3 ms | 89.47% | 49.7 MB | 7.74% |

</div>

## 把到达每个格子的最低代价写回网格

按从上到下、从左到右的顺序更新。内部格把原值加到上方与左方累计代价中的较小者上。首行只能从左来，首列只能从上来。

### 为什么成立

进入任意格子的最后一步必来自上方或左方。两者都在当前格之前计算完成，采用其中较小的最优前缀就能得到当前格的最小总和。

时间复杂度为 `O(mn)`，辅助空间为 `O(1)`。

### 边界条件

起点值只能计入一次。此写法会覆盖网格，若调用方要保留原数据，可用一行滚动数组替代。

### Python 3 · 基础解

```python
class Solution:
    def minPathSum(self, grid):
        for i, row in enumerate(grid):
            for j in range(len(row)):
                if i and j:
                    row[j] += min(grid[i - 1][j], row[j - 1])
                elif i:
                    row[j] += grid[i - 1][j]
                elif j:
                    row[j] += row[j - 1]
        return grid[-1][-1]
```

## 预处理首行首列后就地更新路径代价

先把首行改成前缀和，每进入下一行先更新第一列。内层循环只需取已经计算好的上方和左方代价中的较小者。

首行和首列都只有唯一前驱。其余位置的最优路径只能从上方或左侧到达，两个前驱都是先前已经计算的最优解。

时间为 O(mn)，辅助空间为 O(1)。该写法不保留原网格内容，使用上一行的引用代替反复访问外层列表。

### Python 3 · 对照解

```python
class Solution:
    def minPathSum(self, grid):
        prev = grid[0]
        for i in range(1, len(prev)):
            prev[i] += prev[i - 1]
        for j in range(1, len(grid)):
            row = grid[j]
            row[0] += prev[0]
            for i in range(1, len(row)):
                up = prev[i]
                left = row[i - 1]
                row[i] += up if up < left else left
            prev = row
        return prev[-1]
```

## C++ 与 Java 的实现细节

直接在原网格上存储到达每个格子的最小代价，首行与首列只能从唯一方向进入。时间 O(mn)，辅助空间 O(1)，会改写原数组。

### C++

```cpp
class Solution {
public:
    int minPathSum(vector<vector<int>>& grid) {
        int m = grid.size(), n = grid[0].size();
        for (int j = 1; j < n; j++) grid[0][j] += grid[0][j - 1];
        for (int i = 1; i < m; i++) {
            grid[i][0] += grid[i - 1][0];
            for (int j = 1; j < n; j++) grid[i][j] += min(grid[i - 1][j], grid[i][j - 1]);
        }
        return grid[m - 1][n - 1];
    }
};
```

### Java

```java
class Solution {
    public int minPathSum(int[][] grid) {
        int m = grid.length, n = grid[0].length;
        for (int j = 1; j < n; j++) grid[0][j] += grid[0][j - 1];
        for (int i = 1; i < m; i++) {
            grid[i][0] += grid[i - 1][0];
            for (int j = 1; j < n; j++) grid[i][j] += Math.min(grid[i - 1][j], grid[i][j - 1]);
        }
        return grid[m - 1][n - 1];
    }
}
```

## 本地复核

基础解 通过 2 + 45 组、对照解 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
