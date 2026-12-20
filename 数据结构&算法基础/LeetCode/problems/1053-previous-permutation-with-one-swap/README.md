# 1053. 交换一次的先前排列

[力扣中国站原题](https://leetcode.cn/problems/previous-permutation-with-one-swap/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

最多交换两个元素一次，在严格小于原数组的排列中求字典序最大的一个，不存在则返回原排列。

## 在最后一个下降位置换入最大的较小值

从末尾找到最后一个相邻下降位置，右边已非递减。挑出小于该位置的最大值，若有多个相同值则用最左一个交换。

## 为什么成立

要尽可能接近原排列，首个改变的位置必须尽量靠右，再让换入的值尽可能大。候选相同时，把原来的较大值放得更靠左会使后缀更大。

## Python 3 实现

```python
class Solution:
    def prevPermOpt1(self, arr):
        i = len(arr) - 2
        while i >= 0 and arr[i] <= arr[i + 1]:
            i -= 1
        if i < 0:
            return arr
        j = len(arr) - 1
        while arr[j] >= arr[i]:
            j -= 1
        while arr[j - 1] == arr[j]:
            j -= 1
        arr[i], arr[j] = arr[j], arr[i]
        return arr
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

完全非递减时无法通过一次交换变小。相同元素互换不产生严格更小的排列。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
