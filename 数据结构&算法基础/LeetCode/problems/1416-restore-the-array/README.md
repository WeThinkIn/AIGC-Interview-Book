# 1416. 恢复数组

[力扣中国站原题](https://leetcode.cn/problems/restore-the-array/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

将数字串切分成若干个不带前导零且位于 1 到 k 的整数，求切法数量。

## 滑动累加短数段的前缀方案数

按前缀长度推进。把长度短于 k 位数且首位非零的末段对应方案数放进滑动和。和 k 等长的末段单独按字典序判断。

## 为什么成立

合法末段要么位数更短，要么等长且不超过上界。每种切法都由末段起点及其左侧的一种切法唯一决定，因此各项可直接相加。

## Python 3 实现

```python
class Solution:
    def numberOfArrays(self, s, k):
        mod = 1000000007
        bound = str(k)
        width = len(bound)
        n = len(s)
        dp = [0] * (n + 1)
        dp[0] = 1
        window = 0
        for i in range(1, n + 1):
            if s[i - 1] != "0":
                window += dp[i - 1]
            j = i - width
            if j >= 0 and s[j] != "0":
                window -= dp[j]
                dp[i] = (window + (dp[j] if s[j:i] <= bound else 0)) % mod
            else:
                dp[i] = window % mod
            window %= mod
        return dp[n]
```

时间为 O(n log₁₀(k+1))，辅助空间为 O(n)。

## 边界与验证

零不能作为任何段的起点。k 只有一位时短段窗口为空，完全由等长判断决定。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
