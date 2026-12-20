# 1502. 判断能否形成等差数列

[力扣中国站原题](https://leetcode.cn/problems/can-make-arithmetic-progression-from-sequence/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

判断数组重新排列后能否形成等差数列。

## 由两端反推公差并核对网格位置

若数值不全相同，用极差除以间隔数得到唯一可能的正公差。检查是否整除，以及每个值是否落在合法且互异的位置。

## 为什么成立

按升序看，等差数列的首末两项是最小值与最大值。区间内满足公差的位置恰好有 n 个，若 n 个输入均落在其上且互异，则没有空位。

## Python 3 实现

```python
class Solution:
    def canMakeArithmeticProgression(self, arr):
        lo, hi = min(arr), max(arr)
        if lo == hi:
            return True
        step, r = divmod(hi - lo, len(arr) - 1)
        if r:
            return False
        seen = set()
        for x in arr:
            if x in seen or (x - lo) % step:
                return False
            seen.add(x)
        return True
```

时间为 O(n) 期望，辅助空间为 O(n)。

## 边界与验证

全相同时公差为零，应单独返回真。任意两个数都能形成等差数列。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
