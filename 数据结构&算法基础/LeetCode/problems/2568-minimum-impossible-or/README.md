# 2568. 最小无法得到的或值

[力扣中国站原题](https://leetcode.cn/problems/minimum-impossible-or/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

求无法用原数组任意子序列按位或得到的最小正整数。

## 找最小的缺失二次幂

仅把二的幂累积到掩码中，再用加一进位找最低的零位。

## 为什么成立

要得到只含一个一的值，参与按位或的正数都不能包含其他位，所以该值必须在原数组里。缺失位之前的各个二次幂都已具备，能组合出全部更小正整数。

## Python 3 实现

```python
class Solution:
    def minImpossibleOR(self, nums):
        bits = 0
        for x in nums:
            if x & (x - 1) == 0:
                bits |= x
        return (bits + 1) & ~bits
```

时间为 O(n)，辅助空间为 O(1)，数值在题设位宽内。

## 边界与验证

输入只有含多个置位的数时，最小缺失值为一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 脑筋急转弯 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
