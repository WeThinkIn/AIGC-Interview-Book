# 769. 最多能完成排序的块

[力扣中国站原题](https://leetcode.cn/problems/max-chunks-to-make-sorted/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

将零到 n−1 的排列切成尽量多的可独立排序段。

## 前缀最大值等于下标时切块

扫描过程中维护前缀最大值，等于当前下标就记录一个新的块尾。

## 为什么成立

前 i+1 个值互不相同且非负，最大值为 i 等价于恰好出现了零到 i。这正是前缀可以与后缀独立排序的充要条件，各个满足条件的切点都能保留。

## Python 3 实现

```python
class Solution:
    def maxChunksToSorted(self, arr):
        high = answer = 0
        for i, x in enumerate(arr):
            high = max(high, x)
            answer += high == i
        return answer
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

算法依赖排列条件。若允许重复元素，应改用分块最大值栈等方法。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 贪心 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
