# 712. 两个字符串的最小ASCII删除和

[力扣中国站原题](https://leetcode.cn/problems/minimum-ascii-delete-sum-for-two-strings/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/minimum-ascii-delete-sum-for-two-strings/submissions/764154565/)已核对 94/94 个用例。运行时间 107 ms，击败 **99.49%**，内存 19.3 MB，击败 81.39%。 [查看同语言对比](../../官方判题.md)

只允许从两个字符串中删除字符，使结果相同且被删字符的 ASCII 码总和最小。

## 压缩前缀删除代价表

较短串作为列。逐行更新两个前缀的最小代价，相同末字符可以共同保留，否则取从一侧或另一侧删掉末字符的较小成本。

## 为什么成立

末字符不同时至少一方必须删除。末字符相同时，总可以让公共序列在这两个末尾配对，重排最后一次相同字符的匹配不增加代价。两种情况分别归约到上方、左方或左上方状态。

## Python 3 实现

```python
from itertools import accumulate


class Solution:
    def minimumDeleteSum(self, s1, s2):
        if len(s1) < len(s2):
            s1, s2 = s2, s1
        b = list(map(ord, s2))
        dp = list(accumulate(b, initial=0))
        for x in map(ord, s1):
            diag = dp[0]
            dp[0] += x
            left = dp[0]
            for j, y in enumerate(b, 1):
                up = dp[j]
                if x == y:
                    left = diag
                else:
                    u = up + x
                    left += y
                    if u < left:
                        left = u
                dp[j], diag = left, up
        return dp[-1]
```

时间为 O(mn)，辅助空间为 O(min(m,n))。

## 边界与验证

某个前缀为空时，另一前缀的字符必须全部删除。覆盖旧值前保存左上角代价。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串 · 动态规划 · 最长公共子序列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
