# 903. DI 序列的有效排列

[力扣中国站原题](https://leetcode.cn/problems/valid-permutations-for-di-sequence/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

求由零到 n 的排列中，相邻大小关系与给定的升降串完全一致的方案数。

## 按末项排名做前缀和与后缀和

dp[j] 表示当前前缀最后一项排第 j 位的方案数，排名从零开始。追加上升关系时取严格位于新排名前的旧排名之和，下降时取其余旧排名之和。

## 为什么成立

插入新末项后，原排名不小于新排名的值统一加一，原有大小关系不变。删除末项并缩回排名可唯一还原，因此转移不重不漏。

## Python 3 实现

```python
from itertools import accumulate


class Solution:
    def numPermsDISequence(self, s):
        mod = 10**9 + 7
        dp = [1]
        for sign in s:
            if sign == "I":
                dp = [0] + [x % mod for x in accumulate(dp)]
            else:
                dp = [x % mod for x in accumulate(reversed(dp))][::-1] + [0]
        return sum(dp) % mod
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

只有一个元素时状态为一。升序不允许最小末项，降序不允许最大末项，分别在首尾补零。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
