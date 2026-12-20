# 64. 最小路径和

Hot 100 · 第 92 题 · 多维动态规划

中等 · 算法 · [原题](https://leetcode.cn/problems/minimum-path-sum/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../62/README.md) · [下一题](../5/README.md)

求从网格左上角到右下角的最小路径和。

**数据范围与要求**　网格的行数和列数各为 1 到 200，格子中的数为 0 到 200。只能向右或向下走，起点和终点的数都要计入路径和。

Python 3 本次推荐[对照解](alternative.py)。与内存击败率最高的版本相比，时间击败率高 27.52 个百分点，内存击败率低 1.99 个百分点。若优先内存，可看[基础解](main.py)。

C++ 本次推荐[基础解](solution.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[对照解](Alternative.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/minimum-path-sum/submissions/764030913/) | 66/66 | 8 ms | 68.61% | 20.9 MB | 86.15% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/minimum-path-sum/submissions/764032129/) | 66/66 | 5 ms | 96.14% | 21 MB | 84.16% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/minimum-path-sum/submissions/764170089/) | 66/66 | 0 ms | 100.00% | 14.8 MB | 100.00% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/minimum-path-sum/submissions/764232683/) | 66/66 | 1 ms | 37.16% | 15 MB | 92.84% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/minimum-path-sum/submissions/764170151/) | 66/66 | 3 ms | 89.47% | 49.7 MB | 7.74% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/minimum-path-sum/submissions/764232731/) | 66/66 | 2 ms | 96.90% | 49.6 MB | 25.60% |

</div>

## 把到达每个格子的最低代价写回网格

按从上到下、从左到右的顺序更新。内部格把原值加到上方与左方累计代价中的较小者上。首行只能从左来，首列只能从上来。

### 手推一例

输入为 `grid = [[1,4,1],[2,1,2],[5,1,1]]`。

输出 `6`。

首行累计代价为 [1,5,6]。第二行更新为 [3,4,6]，第三行变为 [8,5,6]。走过的格子依次取值 1、2、1、1、1，总和为 6。

### 为什么成立

进入任意格子的最后一步必来自上方或左方。两者都在当前格之前计算完成，采用其中较小的最优前缀就能得到当前格的最小总和。

时间复杂度为 `O(mn)`，辅助空间为 `O(1)`。

### 边界条件

起点值只能计入一次。此写法会覆盖网格，若调用方要保留原数据，可用一行滚动数组替代。

### 如何选解法

允许修改网格时，可以把每格的代价替换为走到这里的最小路径和。若后面还要读取原网格，就保留一行累计值。扫描方向决定滚动数组需要的长度。若要还原路径，则要另存前驱或回溯已经写入的累计代价。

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

### C++ · 基础解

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

## C++ · 保留原网格，只滚动存储路径和

一维数组里尚未改写的位置保存上一行，到达新格子时左侧位置已经是本行的最短路径和。首行只有唯一方向，单独初始化可以避免无穷大哨兵。时间 O(mn)，额外空间 O(n)，调用后网格保持不变。

### C++ · 对照解

```cpp
class Solution {
public:
    int minPathSum(vector<vector<int>>& grid) {
        vector<int> cost = grid[0];
        partial_sum(cost.begin(), cost.end(), cost.begin());
        for (size_t i = 1; i < grid.size(); ++i) {
            const auto& row = grid[i];
            cost[0] += row[0];
            for (size_t j = 1; j < row.size(); j++)
                cost[j] = min(cost[j - 1], cost[j]) + row[j];
        }
        return cost.back();
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 保留原网格，只滚动存储路径和

一维数组里尚未改写的位置保存上一行，到达新格子时左侧位置已经是本行的最短路径和。首行只有唯一方向，单独初始化可以避免无穷大哨兵。时间 O(mn)，额外空间 O(n)，调用后网格保持不变。

### Java · 对照解

```java
class Solution {
    public int minPathSum(int[][] grid) {
        int n = grid[0].length;
        int[] cost = grid[0].clone();
        for (int j = 1; j < n; ++j)
            cost[j] += cost[j - 1];
        for (int i = 1; i < grid.length; i++) {
            int[] row = grid[i];
            cost[0] += row[0];
            for (int j = 1; j < n; j++) {
                int up = cost[j], left = cost[j - 1];
                cost[j] = (up < left ? up : left) + row[j];
            }
        }
        return cost[n - 1];
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 682 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 64` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
