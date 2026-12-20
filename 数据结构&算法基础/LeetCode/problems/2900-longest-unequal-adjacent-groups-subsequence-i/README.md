# 2900. 最长相邻不相等子序列 I

[力扣中国站原题](https://leetcode.cn/problems/longest-unequal-adjacent-groups-subsequence-i/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2801-2900.md)

按原顺序选出最多的词，要求相邻两个被选中的词所属分组不同。

## 从每段相同分组中取一个词

记录上次选入的分组，遇到一个不同分组时就立即取出当前词。同一连续段内后面的词全部跳过。

## 为什么成立

同一连续段中无法选择两个词，因为没有其他分组可以插在它们之间。每段取一个就达到这个上界，且相邻段的分组天然不同。

## Python 3 实现

```python
class Solution:
    def getLongestSubsequence(self, words, groups):
        out = []
        prev = None
        for word, g in zip(words, groups):
            if g != prev:
                out.append(word)
                prev = g
        return out
```

时间为 O(n)，辅助空间为 O(1) 不计输出。

## 边界与验证

选择的是子序列，需要维持原词序。第一项没有前驱，应当选入。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
