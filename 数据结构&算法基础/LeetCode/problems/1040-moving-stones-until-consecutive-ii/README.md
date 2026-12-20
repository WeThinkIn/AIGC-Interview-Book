# 1040. 移动石子直到连续 II

[力扣中国站原题](https://leetcode.cn/problems/moving-stones-until-consecutive-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

每次把一枚端点石子移到其余石子的内部空位，求变成连续排列所需的最少与最多步数。

## 在长度为 n 的坐标窗口内保留最多石子

排序后滑动窗口保留跨度小于 n 的尽量多的石子，通常只需搬入窗口外的石子。最多步数取去掉左端或右端后可用空位数的较大值。

## 为什么成立

最终连续区间长度为 n，区间外的石子都必须移动。普通窗口可从端点依次填空。若已有 n−1 枚紧挨，唯一空位在端点时不能直接搬入，需要先挪出一个内部空位。最长路径先舍弃较小的端部间隙，之后逐个填补剩余空位。

## Python 3 实现

```python
class Solution:
    def numMovesStonesII(self, stones):
        stones.sort()
        n = len(stones)
        most = max(stones[-2] - stones[0], stones[-1] - stones[1]) - n + 2
        best = n
        left = 0
        for right, x in enumerate(stones):
            while x - stones[left] >= n:
                left += 1
            kept = right - left + 1
            if kept == n - 1 and x - stones[left] == n - 2:
                cost = 2
            else:
                cost = n - kept
            best = min(best, cost)
        return [best, most]
```

时间为 O(n log n)，辅助空间为 O(n)，含排序临时空间。

## 边界与验证

连续时会得到零。若紧挨的一段外只隔一个空位，另一个窗口也会被扫描到，并正确给出一步的较小解。

本地通过 2 组公开输入和 198 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 排序 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
