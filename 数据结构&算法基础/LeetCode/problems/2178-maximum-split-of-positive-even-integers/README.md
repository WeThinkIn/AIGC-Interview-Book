# 2178. 拆分成最多数目的正偶数之和

[力扣中国站原题](https://leetcode.cn/problems/maximum-split-of-positive-even-integers/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

将正整数 S 拆成尽量多的不同正偶数之和，若无解返回空数组。

## 从最小的正偶数开始取，余量并入最后一项

若总和为奇数直接返回空数组。按二、四、六依次选取，直到剩余值不够选下一个数，把剩余偶数全部加到最后一项上。

## 为什么成立

取 k 个不同正偶数的最小和为 k(k+1)。当下一个数已经放不下，增加项数必然超过总和。余量加到最大的数仍保持严格递增且全是偶数。

## Python 3 实现

```python
class Solution:
    def maximumEvenSplit(self, finalSum):
        if finalSum % 2:
            return []
        out = []
        value = 2
        while value <= finalSum:
            out.append(value)
            finalSum -= value
            value += 2
        out[-1] += finalSum
        return out
```

时间为 O(√S)，辅助空间为 O(1) 不计结果。

## 边界与验证

题目的总和为正。最后剩余值可能和前面某项相同，不能把它直接追加为新项。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数学 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
