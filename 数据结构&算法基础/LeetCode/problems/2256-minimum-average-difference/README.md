# 2256. 最小平均差

[力扣中国站原题](https://leetcode.cn/problems/minimum-average-difference/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

按每个下标切开数组，求左右两部分向下取整后的平均值之差的绝对值最小的最早下标。

## 用总和与前缀和计算两边的整数平均值

先求数组总和，再逐项维护左侧和。右侧和由总和减左侧和得到，分别整除各自长度，只有严格变小时才更新下标。

## 为什么成立

扫描时左侧恰好包含当前下标，右侧是余下元素。每个合法切分都被访问，严格改善才替换保证保留同一最小差值的首个位置。

## Python 3 实现

```python
class Solution:
    def minimumAverageDifference(self, nums):
        total = sum(nums)
        n = len(nums)
        s = 0
        best = float("inf")
        for i, x in enumerate(nums, 1):
            s += x
            right = (total - s) // (n - i) if i < n else 0
            d = abs(s // i - right)
            if d < best:
                best = d
                index = i - 1
                if not d:
                    break
        return index
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

右侧为空时平均值按零处理。差值达到零后已经最小，可以直接停止。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
