# 2310. 个位数字为 K 的整数之和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-numbers-with-units-digit-k/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

若干个个位均为 k 的正整数可以重复，求和为指定值的最少项数。

## 只检查末位循环中的前十个计数

目标为零时选空集合。否则从一到十试探项数，检查最小末位总和能否放下，以及剩余差额是否为十的倍数。

## 为什么成立

当 k 为正时可先给每项分 k，再把所有整十的差额补给一项。项数加十不会改变末位，若存在更大的可行项数，减少十项后能把总量重新分配。

## Python 3 实现

```python
class Solution:
    def minimumNumbers(self, num, k):
        if num == 0:
            return 0
        for count in range(1, 11):
            if count * k <= num and (num - count * k) % 10 == 0:
                return count
        return -1
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

k 为零且目标为正时，只要目标能被十整除，一项就足够。零目标的最小项数始终为零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数学 · 动态规划 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
