# 1470. 重新排列数组

[力扣中国站原题](https://leetcode.cn/problems/shuffle-the-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

将两个等长连续半段的元素按原有次序交替排列。

## 交错填充奇偶下标

预先分配完整数组。把前半段复制到零基偶数位置，后半段复制到奇数位置。

## 为什么成立

第 i 对元素的目标位置必然是 2i 和 2i+1。两次步长为二的切片赋值恰好覆盖这些位置。

## Python 3 实现

```python
class Solution:
    def shuffle(self, nums, n):
        out = [0] * (2 * n)
        out[::2] = nums[:n]
        out[1::2] = nums[n:]
        return out
```

时间为 O(n)，辅助空间为 O(n)，含切片副本。

## 边界与验证

两半段长度都是 n，步长切片的目标数与来源数一致。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
