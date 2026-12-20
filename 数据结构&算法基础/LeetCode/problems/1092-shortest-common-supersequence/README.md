# 1092. 最短公共超序列

[力扣中国站原题](https://leetcode.cn/problems/shortest-common-supersequence/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

返回同时包含两个输入串作为子序列的最短字符串。

## 沿最长公共子序列表反向合并两个字符串

先用无符号短整型表记录两串各前缀的最长公共子序列长度。倒推时相同末字符只写一次，不同则从保留较长公共子序列的一侧退回并写入相应字符。

## 为什么成立

两个输入在超序列中共用的位置必然构成公共子序列，共用位置越多，超序列越短。回溯方案恰好共用了一个最长公共子序列，长度达到 m+n 减去公共子序列长度的下界。

## Python 3 实现

```python
from array import array


class Solution:
    def shortestCommonSupersequence(self, str1, str2):
        m, n = len(str1), len(str2)
        dp = [array("H", [0]) * (n + 1) for _ in range(m + 1)]
        for i, x in enumerate(str1, 1):
            row = dp[i]
            prev = dp[i - 1]
            for j, y in enumerate(str2, 1):
                if x == y:
                    row[j] = prev[j - 1] + 1
                else:
                    row[j] = prev[j] if prev[j] > row[j - 1] else row[j - 1]
        out = []
        i, j = m, n
        while i and j:
            if str1[i - 1] == str2[j - 1]:
                i -= 1
                j -= 1
                out.append(str1[i])
            elif dp[i - 1][j] >= dp[i][j - 1]:
                i -= 1
                out.append(str1[i])
            else:
                j -= 1
                out.append(str2[j])
        return str1[:i] + str2[:j] + "".join(reversed(out))
```

时间为 O(mn)，辅助空间为 O(mn)。

## 边界与验证

题目长度至多一千，短整型足以记录公共长度。某一串用尽后要把另一串的剩余前缀接在最前面。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划 · 最长公共子序列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
