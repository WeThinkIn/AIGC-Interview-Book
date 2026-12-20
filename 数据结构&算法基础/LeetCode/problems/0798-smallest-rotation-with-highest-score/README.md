# 798. 得分最高的最小轮调

[力扣中国站原题](https://leetcode.cn/problems/smallest-rotation-with-highest-score/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

每次把数组左移一位，值不大于新下标就得分，求最大得分对应的最小轮调次数。

## 统计每次轮调会失分的元素

每个元素从下标等于自身值再左移一格时会失去一分，提前把这个时刻记入差分表。每轮另有一个元素从开头回到末尾，统一加一。

## 为什么成立

轮调 k 次后第 i 项的下标为 (i−k) 对 n 取模，因此跨过阈值的时刻为 (i−x+1) 对 n 取模。值为零时失分项和回到末尾的加分恰好相抵。相对初始分的变化足以决定最大位置。

## Python 3 实现

```python
class Solution:
    def bestRotation(self, nums):
        n = len(nums)
        changes = [0] * n
        for i, x in enumerate(nums):
            changes[(i - x + 1) % n] -= 1
        best = score = index = 0
        for k in range(1, n):
            score += 1 + changes[k]
            if score > best:
                best, index = score, k
        return index
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

从零次轮调开始，只有严格更高时更新答案，就能保留并列时最小的下标。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
