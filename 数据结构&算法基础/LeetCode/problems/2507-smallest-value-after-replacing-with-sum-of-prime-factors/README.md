# 2507. 使用质因数之和替换后可以取到的最小值

[力扣中国站原题](https://leetcode.cn/problems/smallest-value-after-replacing-with-sum-of-prime-factors/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

每次把正整数替换为所有质因数之和，重复因子重复计算，求操作中能达到的最小值。

## 逐次分解质因数直到数值不再下降

每轮先除尽二，再试除所有必要的奇数，把成功除出的因子逐个加到总和。最后若还有大于一的余数也计入，比较新旧数值是否相等。

## 为什么成立

对两个至少为二的因数，和不会超过乘积，只有二乘二时相等。合数继续拆到质数不会增大和，除四外的合数至少为六，替换后至多为原值的一半加二，故总试除量由几何级数控制。

## Python 3 实现

```python
class Solution:
    def smallestValue(self, n):
        while True:
            x = n
            d = 2
            total = 0
            while d * d <= x:
                while x % d == 0:
                    total += d
                    x //= d
                d = 3 if d == 2 else d + 2
            if x > 1:
                total += x
            if total == n:
                return n
            n = total
```

时间为 O(√n)，按定长整数计，辅助空间为 O(1)。

## 边界与验证

质数和四会保持不变，必须及时停止。存在多重质因数时不能只计一次。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 数论 · 素性测试 · 筛法

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
