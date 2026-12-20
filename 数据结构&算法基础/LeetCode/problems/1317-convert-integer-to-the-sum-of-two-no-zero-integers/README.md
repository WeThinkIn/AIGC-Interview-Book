# 1317. 将整数转换为两个无零整数的和

[力扣中国站原题](https://leetcode.cn/problems/convert-integer-to-the-sum-of-two-no-zero-integers/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

把不小于二的整数拆成两个十进制表示中都不含零的正整数。

## 从低位构造不会让减法结果出现零的数字

从低位向高位决定第一个加数的数字。若当前余量个位为一，选择二，否则选择一。扣除所选数字后整除十，继续处理借位后的高位。

## 为什么成立

所选数字始终非零，且与余量的个位不同，因此对应差的个位一定非零。剩余高位为零或一时即可停止，后一种情况会让第二个加数留下最高位一。

## Python 3 实现

```python
class Solution:
    def getNoZeroIntegers(self, n):
        a = 0
        place = 1
        rest = n
        while rest > 1:
            digit = 2 if rest % 10 == 1 else 1
            a += digit * place
            rest = (rest - digit) // 10
            place *= 10
        return [a, n - a]
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

个位为零时选一会自然向高位借位。不能在余量只剩一时继续选二，否则会得到负的高位。

本地通过 2 组公开输入和 9999 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
