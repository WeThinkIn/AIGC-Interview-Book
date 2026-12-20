# 1015. 可被 K 整除的最小整数

[力扣中国站原题](https://leetcode.cn/problems/smallest-integer-divisible-by-k/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

求能被 k 整除且十进制全为一的最短正整数的位数。

## 跟踪全一十进制数的余数

每追加一个一，余数变为原余数乘十加一再模 k。按长度递增测试，最多考察 k 个余数。

## 为什么成立

若 k 个余数都非零，必有两项相同。对应数相减是一个较短的全一数乘十的某次幂，且被 k 整除。k 与十互质时可去掉十的幂，和全部非零的假设矛盾。

## Python 3 实现

```python
class Solution:
    def smallestRepunitDivByK(self, k):
        if k % 2 == 0 or k % 5 == 0:
            return -1
        r = 0
        for i in range(1, k + 1):
            r = (10 * r + 1) % k
            if not r:
                return i
        return -1
```

时间为 O(k)，辅助空间为 O(1)。

## 边界与验证

k 含二或五因子时，末位一不可能整除，立即返回负一。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 数学 · 抽屉原理

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
