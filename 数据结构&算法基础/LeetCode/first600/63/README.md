# 63. 不同路径 II

中等 · 算法 · [原题](https://leetcode.cn/problems/unique-paths-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../62/README.md) · [下一题](../64/README.md)

只能向右或向下移动，求绕开障碍从左上角走到右下角的路径数量。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/unique-paths-ii/submissions/764035049/) | 43/43 | 0 ms | 100.00% | 19.3 MB | 26.14% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 障碍格清零，其余格合并上方和左侧路径

用一行数组保存路径数。更新前的同一列表示上方格子，刚写入的前一列表示左侧格子。遇到障碍就把该列清零。

### 为什么成立

到达正常格子的路径按最后一步来自上方或左侧分成不相交的两类。障碍格没有任何路径能经过，所以其贡献必须清空。

时间复杂度为 `O(mn)`，辅助空间为 `O(n)`。

### 边界条件

起点或终点有障碍时答案为 0。第一行遇到障碍后，障碍右侧的格子没有从上方绕行的路径。

### Python 3

```python
class Solution:
    def uniquePathsWithObstacles(self, obstacleGrid: list[list[int]]) -> int:
        if obstacleGrid[0][0] or obstacleGrid[-1][-1]:
            return 0
        n = len(obstacleGrid[0])
        ways = [0] * (n + 1)
        ways[1] = 1
        for row in obstacleGrid:
            for j, wall in enumerate(row, 1):
                if wall:
                    ways[j] = 0
                else:
                    ways[j] += ways[j - 1]
        return ways[n]
```

## C++ 与 Java 的实现细节

一维数组从上到下滚动，遇到障碍立即清零，否则把上方和左侧路径数相加。起点初始为一，若起点被阻塞会在首步清零。时间 O(mn)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    int uniquePathsWithObstacles(vector<vector<int>>& obstacleGrid) {
        int n = obstacleGrid[0].size();
        vector<unsigned> dp(n);
        dp[0] = 1;
        for (const auto& row : obstacleGrid)
            for (int j = 0; j < n; j++) {
                if (row[j] != 0)
                    dp[j] = 0;
                else if (j != 0)
                    dp[j] = dp[j] + dp[j - 1];
            }
        return dp[n - 1];
    }
};
```

### Java

```java
class Solution {
    public int uniquePathsWithObstacles(int[][] obstacleGrid) {
        int n = obstacleGrid[0].length;
        int[] dp = new int[n];
        dp[0] = 1;
        for (int[] row : obstacleGrid)
            for (int j = 0; j < n; j++) {
                if (row[j] != 0)
                    dp[j] = 0;
                else if (j != 0)
                    dp[j] = dp[j] + dp[j - 1];
            }
        return dp[n - 1];
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 10 组、Java 通过 2 + 10 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
