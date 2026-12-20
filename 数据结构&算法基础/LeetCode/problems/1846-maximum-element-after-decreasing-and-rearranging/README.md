# 1846. 减小和重新排列数组后的最大元素

[力扣中国站原题](https://leetcode.cn/problems/maximum-element-after-decreasing-and-rearranging/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

允许缩小和重排正整数，要求首项为一且相邻差至多一，求最大可能元素。

## 按数值分桶推高可实现的末项

最大值不会超过数组长度，因此将大值归到 n 桶。按桶从小到大处理，若当前末项最大可达 h，加入 c 个上限为 i 的元素后可达 min(i,h+c)。

## 为什么成立

任何能达到峰值的方案都必须经过从一到峰值的每一级。把数按上限升序使用，可以逐级升高或停在原高度，不浪费更大的上限。每个新元素最多上升一级，且不能超过自身，递推恰好达到两者限制。

## Python 3 实现

```python
class Solution:
    def maximumElementAfterDecrementingAndRearranging(self, arr):
        n = len(arr)
        freq = [0] * (n + 1)
        for x in arr:
            freq[min(x, n)] += 1
        best = 0
        for i, c in enumerate(freq):
            best = min(i, best + c)
        return best
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

多个相同元素也可承担不同高度。第一桶有很多一时只能保持在一。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
