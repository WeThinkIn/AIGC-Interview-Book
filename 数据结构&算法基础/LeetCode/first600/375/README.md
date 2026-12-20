# 375. 猜数字大小 II

中等 · 算法 · [原题](https://leetcode.cn/problems/guess-number-higher-or-lower-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../374/README.md) · [下一题](../376/README.md)

猜错数字 x 要支付 x，求保证猜中一到 n 内任一目标所需的最少资金。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/guess-number-higher-or-lower-ii/submissions/764046333/) | 47/47 | 1151 ms | 75.70% | 19.9 MB | 77.78% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 在每个候选区间上最小化最坏费用

按区间长度的依赖顺序填表。固定第一次猜测 x，若猜错，剩余范围变成左右两个区间之一，按其中较贵的最优策略准备资金。枚举 x 取最小值。

### 为什么成立

为了保证成功，第一次猜错后必须能处理两种回答，费用下界是 x 加两个子区间费用的较大值。在较优的第一次选择后分别执行子区间策略即可达到下界。

时间复杂度为 `O(n³)`，辅助空间为 `O(n²)`。

### 边界条件

空区间和单元素区间后续都不用付费。最后猜中时没有额外支出。

### Python 3

```python
class Solution:
    def getMoneyAmount(self, n):
        dp = [[0] * (n + 2) for _ in range(n + 2)]
        for lo in range(n - 1, 0, -1):
            for hi in range(lo + 1, n + 1):
                best = hi + dp[lo][hi - 1]
                for x in range(lo, hi):
                    value = x + max(dp[lo][x - 1], dp[x + 1][hi])
                    if value < best:
                        best = value
                dp[lo][hi] = best
        return dp[1][n]
```

## C++ 与 Java 的实现细节

区间内尝试不同的第一次猜测。猜错后必须承担更贵一侧的后续代价，对这些最坏代价取最小值。猜最右端不会优于猜其前一个数，单点区间免费。时间 O(n³)，空间 O(n²)。

### C++

```cpp
class Solution {
public:
    int getMoneyAmount(int n) {
        vector<vector<int>> dp(n + 2, vector<int>(n + 2));
        for (int l = n - 1; l >= 1; l--)
            for (int r = l + 1; r <= n; r++) {
                int best = INT_MAX;
                for (int x = l; x < r; x++)
                    best = min(best, x + max(dp[l][x - 1], dp[x + 1][r]));
                dp[l][r] = best;
            }
        return dp[1][n];
    }
};
```

### Java

```java
class Solution {
    public int getMoneyAmount(int n) {
        int[][] dp = new int[n + 2][n + 2];
        for (int l = n - 1; l >= 1; l--)
            for (int r = l + 1; r <= n; r++) {
                int best = Integer.MAX_VALUE;
                for (int x = l; x < r; x++)
                    best = Math.min(best, x + Math.max(dp[l][x - 1], dp[x + 1][r]));
                dp[l][r] = best;
            }
        return dp[1][n];
    }
}
```

## 本地复核

Python 3 通过 3 + 75 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
