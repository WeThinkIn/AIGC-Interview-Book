# 312. 戳气球

困难 · 算法 · [原题](https://leetcode.cn/problems/burst-balloons/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../311/README.md) · [下一题](../313/README.md)

每戳破一个气球可获得它与当前左右邻居数值的乘积，求最大总收益。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/burst-balloons/submissions/764044254/) | 73/73 | 1069 ms | 99.52% | 21.9 MB | 61.99% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 枚举开区间内最后戳破的气球

先移除零值气球，在两端补一。令 dp[i][j] 表示保留两个端点时戳完中间气球的最大收益，枚举最后被戳的 k，合并两侧区间和最后一步的乘积。

### 为什么成立

最后一步时 k 的邻居必为固定端点。在此之前 k 将两侧分开，因此两边最优收益可独立取得。数值均非负，零值提前移除不会降低其他步骤的收益。

时间复杂度为 `O(n³)`，辅助空间为 `O(n²)`。

### 边界条件

空区间收益为零。左端点递减、右端点递增可保证两个较小区间都已计算。

### Python 3

```python
class Solution:
    def maxCoins(self, nums):
        a = [1] + [x for x in nums if x] + [1]
        n = len(a)
        dp = [[0] * n for _ in range(n)]
        for i in range(n - 3, -1, -1):
            row = dp[i]
            for j in range(i + 2, n):
                factor = a[i] * a[j]
                best = 0
                for k in range(i + 1, j):
                    coins = row[k] + dp[k][j] + factor * a[k]
                    if coins > best:
                        best = coins
                row[j] = best
        return dp[0][-1]
```

## C++ 与 Java 的实现细节

所有分值非负，零气球可以先戳掉。枚举开区间内最后戳破的位置，此时两侧邻居固定为区间端点，两个子问题可独立求解。时间 O(n³)，空间 O(n²)。

### C++

```cpp
class Solution {
public:
    int maxCoins(vector<int>& nums) {
        int n = 2;
        vector<int> a{1};
        for (int x : nums)
            if (x > 0) {
                a.push_back(x);
                n++;
            }
        a.push_back(1);
        vector<vector<int>> dp(n, vector<int>(n));
        for (int l = n - 3; l >= 0; l--)
            for (int r = l + 2; r < n; r++) {
                int w = a[l] * a[r];
                for (int k = l + 1; k < r; k++)
                    dp[l][r] = max(dp[l][r], dp[l][k] + dp[k][r] + w * a[k]);
            }
        return dp[0][n - 1];
    }
};
```

### Java

```java
class Solution {
    public int maxCoins(int[] nums) {
        int n = 1;
        int[] a = new int[nums.length + 2];
        a[0] = 1;
        for (int x : nums)
            if (x > 0) a[n++] = x;
        a[n++] = 1;
        int[][] dp = new int[n][n];
        for (int l = n - 3; l >= 0; l--)
            for (int r = l + 2; r < n; r++) {
                int w = a[l] * a[r];
                for (int k = l + 1; k < r; k++)
                    dp[l][r] = Math.max(dp[l][r], dp[l][k] + dp[k][r] + w * a[k]);
            }
        return dp[0][n - 1];
    }
}
```

## 本地复核

Python 3 通过 2 + 75 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
