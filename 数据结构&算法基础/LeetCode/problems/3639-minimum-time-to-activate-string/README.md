# 3639. 变为活跃状态的最小时间

[力扣中国站原题](https://leetcode.cn/problems/minimum-time-to-activate-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3601-3700.md)

按给定顺序把字符改成星号，求至少包含一个星号的子串数首次达到 k 时的时刻。

## 逆序恢复字符，按左右连续段计算减少的子串数

从所有字符都是星号的状态逆推。去掉一个星号时，读取其左、右两段连续普通字符的长度 a 和 b，失去最后一颗星号的子串恰好有 (a+1)(b+1) 个。

## 为什么成立

失效子串必须包含刚刚恢复的位置，左右边界可在各自连续段内独立选择。逆序数目单调减少，首次低于阈值之前就是正向首次达到阈值的时刻。

## Python 3 实现

```python
class Solution:
    def minTime(self, s, order, k):
        n = len(s)
        total = n * (n + 1) // 2
        if k > total:
            return -1
        length = [0] * (n + 2)
        for t in range(n - 1, -1, -1):
            i = order[t] + 1
            a = length[i - 1]
            b = length[i + 1]
            total -= (a + 1) * (b + 1)
            if total < k:
                return t
            length[i - a] = length[i + b] = a + b + 1
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

只更新合并后连续段两端的长度即可，未来恢复的位置只会接触到段的边界。若所有子串都不够 k 个，返回负一。

本地通过 3 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
