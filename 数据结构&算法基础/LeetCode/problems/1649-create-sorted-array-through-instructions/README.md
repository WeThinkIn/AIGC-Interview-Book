# 1649. 通过指令创建有序数组

[力扣中国站原题](https://leetcode.cn/problems/create-sorted-array-through-instructions/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

按顺序向有序序列插入整数，每次支付严格小于和严格大于当前值的元素数中的较小者，求总费用。

## 用树状数组统计严格小于和严格大于的个数

以数值为下标维护频数树状数组，查询到 x−1 的前缀总量和到 x 的前缀总量，从已插入个数中扣除后者得到严格较大的数量。

## 为什么成立

插入前所有树状数组计数对应已处理元素。两次前缀查询分别排除等值元素的两侧影响，给出精确成本后再更新频数。

## Python 3 实现

```python
class Solution:
    def createSortedArray(self, instructions):
        mod = 1000000007
        m = max(instructions)
        tree = [0] * (m + 1)

        def prefix(i):
            s = 0
            while i:
                s += tree[i]
                i -= i & -i
            return s

        ans = 0
        for size, x in enumerate(instructions):
            ans += min(prefix(x - 1), size - prefix(x))
            while x <= m:
                tree[x] += 1
                x += x & -x
        return ans % mod
```

时间为 O(n log(U+1))，U 为最大输入值，辅助空间为 O(U)。

## 边界与验证

输入均为正数，可直接使用一基下标。重复值既不计入较小项，也不计入较大项。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树状数组 · 线段树 · 数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
