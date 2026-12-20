# 2154. 将找到的值乘以 2

[力扣中国站原题](https://leetcode.cn/problems/keep-multiplying-found-values-by-two/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

每次在数组中找到当前值就把它翻倍，求最后停下的值。

## 用位掩码查找首次缺失的二次幂倍数

对每个数检查它是不是初值乘二的某个非负整数次幂。若是，就把对应商作为单个二进制位并入掩码，最后求最低的未置位。

## 为什么成立

可到达的值按初值的一倍、两倍、四倍依次排列。掩码加一时最低的零变成一，更低位清零，再与原数的按位取反相与，恰好留下首次缺失的倍数。

## Python 3 实现

```python
class Solution:
    def findFinalValue(self, nums, original):
        mask = 0
        for x in nums:
            q, r = divmod(x, original)
            if r == 0 and q & (q - 1) == 0:
                mask |= q
        return original * ((mask + 1) & ~mask)
```

时间为 O(n)，辅助空间为 O(1)，题设范围内掩码最多十位。

## 边界与验证

所有输入都是正整数。重复出现的倍数只标记一次，初值缺失时直接得到一倍。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 排序 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
