# 2911. 得到 K 个半回文串的最少修改次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-changes-to-make-k-semi-palindromes/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2901-3000.md)

把字符串划分成 k 段，让每段在某个合法步长分组后各组都是回文，求最少改动字符数。

## 按等长块的首尾差异预处理半回文代价

固定步长 d，把一段看成若干个长度为 d 的块。首块和尾块内相同偏移的字符必须相等，移除这两块后继续处理内部。用不同偏移下的失配前缀和常数时间求两块差异。最后做分段动态规划。

## 为什么成立

各组的对称字符对彼此独立，每个不等字符对只需改动一次。每个步长枚举其整数倍长度，保存最小区间代价。最后一段的起点把总成本分成前缀最优值与最后一段成本。

## Python 3 实现

```python
class Solution:
    def minimumChanges(self, s, k):
        n = len(s)
        diff = [[]]
        for gap in range(1, n):
            prefix = [0]
            for i in range(n - gap):
                prefix.append(prefix[-1] + (s[i] != s[i + gap]))
            diff.append(prefix)
        cost = [[n] * (n + 1) for _ in range(n)]
        for d in range(1, n // 2 + 1):
            history = [[0] * (n + 1), [0] * (n + 1)]
            for blocks in range(2, n // d + 1):
                size = blocks * d
                sums = diff[size - d]
                prev = history[blocks & 1]
                row = []
                for i in range(n - size + 1):
                    value = sums[i + d] - sums[i] + prev[i + d]
                    row.append(value)
                    if value < cost[i][i + size]:
                        cost[i][i + size] = value
                history[blocks & 1] = row
        dp = [0] + [n] * n
        for parts in range(1, k + 1):
            nxt = [n] * (n + 1)
            for j in range(2 * parts, n - 2 * (k - parts) + 1):
                nxt[j] = min(dp[i] + cost[i][j] for i in range(2 * (parts - 1), j - 1))
            dp = nxt
        return dp[n]
```

时间为 O(n² log n+kn²)，辅助空间为 O(n²)。

## 边界与验证

长度一没有合法真因数，分段时每段至少包含两个字符。奇数块时中间一块无需改动。

本地通过 1 组公开输入和 145 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

双指针 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
