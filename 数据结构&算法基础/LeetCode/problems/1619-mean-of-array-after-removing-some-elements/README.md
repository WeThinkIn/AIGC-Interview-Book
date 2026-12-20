# 1619. 删除某些元素后的数组均值

[力扣中国站原题](https://leetcode.cn/problems/mean-of-array-after-removing-some-elements/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

求去掉最低和最高各百分之五元素之后的数组均值。

## 将两端各百分之五的样本剔除

升序排序后两端分别截去 n/20 项，对剩余部分求和并除以剩下的元素个数。

## 为什么成立

排序后两端恰为指定数量的最小值与最大值。边界处即使数值相同，交换相等项的去留也不影响总和。

## Python 3 实现

```python
class Solution:
    def trimMean(self, arr):
        arr.sort()
        k = len(arr) // 20
        return sum(arr[k:-k]) / (len(arr) - 2 * k)
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

题目保证长度至少二十且为二十的倍数，因此截去的数量是正整数。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
