# LCP 11. 期望个数统计

[力扣中国站原题](https://leetcode.cn/problems/qi-wang-ge-shu-tong-ji/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

两位审核者各自随机排列同分者，求两份排序中同一位置出现同一个人的期望次数。

## 按同分组拆开期望

把分数相同的候选人分组。每组无论有多少人，平均都会贡献一次位置重合，因此直接返回分数种类数。

## 为什么成立

一个大小为 m 的同分组占据固定的 m 个位置。在其中任一位置，两份独立排列选到同一人的概率是 1/m。由期望线性性，该组贡献正好为一。

## Python 3 实现

```python
class Solution:
    def expectNumber(self, scores):
        return len(set(scores))
```

时间为 平均 O(n)，辅助空间为 O(u)，u 为不同分值数。

## 边界与验证

各位置的重合事件无需相互独立。分数相同也仍然是不同的人。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 数学 · 概率与统计

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
