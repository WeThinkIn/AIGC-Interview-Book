# 2370. 最长理想子序列

[力扣中国站原题](https://leetcode.cn/problems/longest-ideal-subsequence/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

从小写字母串中选出最长子序列，使相邻所选字母在字母表上的距离不超过 k。

## 按最后一个字符保存最长长度

按顺序扫描，数组按字母记录已有子序列的最大长度。当前字符只需查找字母编号相距不超过 k 的那些状态，取最大值后加一。

## 为什么成立

同一末字母的较短序列可接的后续字符与较长序列一致，只保留最长即可。候选范围包括当前字母，所以新状态一定优于原先以这个字母结尾的状态。

## Python 3 实现

```python
class Solution:
    def longestIdealString(self, s, k):
        best = [0] * 26
        for ch in s:
            i = ord(ch) - 97
            best[i] = 1 + max(best[max(0, i - k) : i + k + 1])
        return max(best)
```

时间为 O(n min(26,2k+1))，辅助空间为 O(26)。

## 边界与验证

字母表不循环，左边界不能用负切片下标。k 为零时只能接相同字母。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
