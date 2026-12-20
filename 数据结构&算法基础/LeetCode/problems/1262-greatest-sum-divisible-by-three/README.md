# 1262. 可被三整除的最大和

[力扣中国站原题](https://leetcode.cn/problems/greatest-sum-divisible-by-three/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

从正整数数组选出一个子集，使其和能被三整除且尽量大。

## 仅维护两种非零余数的最小两项

先求全部元素之和。若总和余一，比较删除一个余一元素和两个余二元素的成本。余二时对称处理。

## 为什么成立

正数条件下删除越少的总重量越好。如果删除集合含余零元素、一对余一余二或三个相同余数，都可以把这部分放回而不改变最终余数，因此最优删除只需考虑列出的组合。

## Python 3 实现

```python
class Solution:
    def maxSumDivThree(self, nums):
        total = 0
        a = b = c = d = float("inf")
        for x in nums:
            total += x
            if x % 3 == 1:
                if x < a:
                    a, b = x, a
                elif x < b:
                    b = x
            elif x % 3 == 2:
                if x < c:
                    c, d = x, c
                elif x < d:
                    d = x
        if total % 3 == 1:
            return total - min(a, c + d)
        if total % 3 == 2:
            return total - min(c, a + b)
        return total
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

每种余数分别保存最小与次小元素，不足时用正无穷。空集和为零，始终是可行结果。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 动态规划 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
