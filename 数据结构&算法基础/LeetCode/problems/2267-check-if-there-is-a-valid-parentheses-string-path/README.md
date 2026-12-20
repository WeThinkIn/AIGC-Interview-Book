# 2267. 检查是否有合法括号字符串路径

[力扣中国站原题](https://leetcode.cn/problems/check-if-there-is-a-valid-parentheses-string-path/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

从左上只向右或向下走到右下，判断路径经过的括号能否组成合法括号串。

## 用位集表示每个格子可达的括号余额

每个格子用一个整数表示可能的未闭合左括号数量。将上方与左方的位集取并，再按当前括号左移或右移一位，滚动保留一行。

## 为什么成立

路径到达当前位置只能来自两个前驱，合并后加一或减一对应读入当前括号。右移会自动丢弃从零变负的情况，留下的都是所有前缀合法的路径。终点第零位表示刚好全部闭合。

## Python 3 实现

```python
class Solution:
    def hasValidPath(self, grid):
        m, n = len(grid), len(grid[0])
        if (m + n) % 2 == 0 or grid[0][0] == ")" or grid[-1][-1] == "(":
            return False
        dp = [0] * (n + 1)
        dp[1] = 1
        for row in grid:
            for j, c in enumerate(row, 1):
                mask = dp[j] | dp[j - 1]
                dp[j] = mask << 1 if c == "(" else mask >> 1
        return bool(dp[n] & 1)
```

时间为 O(mn⌈(m+n)/w⌉)，w 为机器字长，辅助空间为 O(n⌈(m+n)/w⌉) 个机器字。

## 边界与验证

路径长度为奇数、起点为右括号或终点为左括号时必然无解。起点之前的空路径余额为零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 矩阵 · 括号序列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
