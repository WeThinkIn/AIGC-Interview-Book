# 221. 最大正方形

中等 · 算法 · [原题](https://leetcode.cn/problems/maximal-square/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../220/README.md) · [下一题](../222/README.md)

求只包含字符 1 的最大正方形面积。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/maximal-square/submissions/764042623/) | 81/81 | 48 ms | 99.40% | 32.8 MB | 15.74% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用三个邻接正方形扩展边长

把每格看作候选正方形的右下角。当前格为 1 时，取上、左、左上三处最大边长的最小值加一。用一行数组和一个临时变量保留所需状态。

### 为什么成立

边长为 k 的全一正方形必然包含三个相应的 k−1 阶子正方形。反过来，它们和当前格正好能覆盖整个正方形，所以上界可以达到。

时间复杂度为 `O(mn)`，辅助空间为 `O(n)，n 为列数`。

### 边界条件

更新前保存原来的上方值，供下一格充当左上角。矩阵元素是字符，最后还要把边长平方。

### Python 3

```python
class Solution:
    def maximalSquare(self, matrix):
        dp = [0] * (len(matrix[0]) + 1)
        best = 0
        for row in matrix:
            diag = 0
            for j, c in enumerate(row, 1):
                above = dp[j]
                if c == "1":
                    dp[j] = min(above, dp[j - 1], diag) + 1
                    if dp[j] > best:
                        best = dp[j]
                else:
                    dp[j] = 0
                diag = above
        return best * best
```

## C++ 与 Java 的实现细节

滚动数组保存上一行以各列结尾的最大边长。覆盖前先暂存左上角，遇到 1 时取左边、上边和左上角的最小值加一。时间 O(mn)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    int maximalSquare(vector<vector<char>>& matrix) {
        int n = matrix[0].size(), best = 0;
        vector<int> dp(n + 1);
        for (auto& row : matrix) {
            int diag = 0;
            for (int j = 1; j <= n; j++) {
                int up = dp[j];
                dp[j] = row[j - 1] == '0' ? 0 : 1 + min(diag, min(up, dp[j - 1]));
                diag = up;
                best = max(best, dp[j]);
            }
        }
        return best * best;
    }
};
```

### Java

```java
class Solution {
    public int maximalSquare(char[][] matrix) {
        int n = matrix[0].length, best = 0;
        int[] dp = new int[n + 1];
        for (char[] row : matrix) {
            int diag = 0;
            for (int j = 1; j <= n; j++) {
                int up = dp[j];
                dp[j] = row[j - 1] == '0' ? 0 : 1 + Math.min(diag, Math.min(up, dp[j - 1]));
                diag = up;
                best = Math.max(best, dp[j]);
            }
        }
        return best * best;
    }
}
```

## 本地复核

Python 3 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
