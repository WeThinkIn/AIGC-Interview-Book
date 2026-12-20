# 960. 删列造序 III

[力扣中国站原题](https://leetcode.cn/problems/delete-columns-to-make-sorted-iii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

删除相同的一组列，使每一行内部从左到右都非递减，求最少删除数。

## 取所有行共同非递减的最长列子序列

把每列视作一个 m 维向量。以列 j 结尾时，尝试接到所有较早且各分量不大于它的列之后。

## 为什么成立

所有行的大小关系都具有传递性，只需比较相邻保留列即可。最少删除数等于总列数减去最长可保留序列长度。

## Python 3 实现

```python
class Solution:
    def minDeletionSize(self, strs):
        cols = list(zip(*strs))
        dp = [1] * len(cols)
        for j, b in enumerate(cols):
            for i in range(j):
                if dp[i] >= dp[j] and all(x <= y for x, y in zip(cols[i], b)):
                    dp[j] = dp[i] + 1
        return len(cols) - max(dp)
```

时间为 O(mn²)，辅助空间为 O(mn)。

## 边界与验证

n 为列数。相同列可同时保留，各行之间无需比较字典序。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
