# 628. 三个数的最大乘积

[力扣中国站原题](https://leetcode.cn/problems/maximum-product-of-three-numbers/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/maximum-product-of-three-numbers/submissions/764149965/)已核对 98/98 个用例。运行时间 5 ms，击败 **98.38%**，内存 20.4 MB，击败 5.18%。 [查看同语言对比](../../官方判题.md)

求三个不同位置的数能得到的最大乘积。

## 只保留两端的五个极值

保留三个最大值和两个最小值，在三个最大值相乘和最大值乘两个最小值之间选更大者。

## 为什么成立

正乘积要么由三个正数得到，要么由一个正数与两个负数得到，两类都取绝对值最大的对应端点。若无法得正数，有零就取零，全部为负时应取最接近零的三个数。

## Python 3 实现

```python
from heapq import nlargest, nsmallest


class Solution:
    def maximumProduct(self, nums):
        a, b, c = nlargest(3, nums)
        x, y = nsmallest(2, nums)
        return max(a * b * c, a * x * y)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

用固定大小的堆选择极值，保留重复值的出现次数。恰有一个负数且全数组只有三项时两种表达式相同。

本地通过 3 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 数学 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
