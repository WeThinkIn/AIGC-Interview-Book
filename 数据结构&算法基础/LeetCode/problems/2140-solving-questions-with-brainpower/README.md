# 2140. 解决智力问题

[力扣中国站原题](https://leetcode.cn/problems/solving-questions-with-brainpower/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

按顺序浏览问题，作答会强制跳过后面若干题，也可直接放弃，求最高总分。

## 倒序计算每个后缀的最高得分

用 best[i] 保存从第 i 题开始能拿到的最高分。比较放弃当前题和拿到当前分数后跳至下个允许位置的两种收益。

## 为什么成立

每个可行方案第一步只有这两种选择。后面的限制完全由新的起始位置确定，倒序填表时两个后缀的最优值都已经确定。

## Python 3 实现

```python
class Solution:
    def mostPoints(self, questions):
        n = len(questions)
        best = [0] * (n + 1)
        for i in range(n - 1, -1, -1):
            score, skip = questions[i]
            j = i + 1 + skip
            if j < n:
                score += best[j]
            best[i] = max(best[i + 1], score)
        return best[0]
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

跳过区间超过末尾时只获得当前题分数，空后缀的得分是零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
