# 829. 连续整数求和

[力扣中国站原题](https://leetcode.cn/problems/consecutive-numbers-sum/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

求将正整数写成若干个连续正整数之和的方法数。

## 统计目标数的奇因子个数

去掉二的所有因子，然后分解剩余奇数。每种质因子可从零次选到其实际指数，将选择数相乘。

## 为什么成立

若首项是 a、长度为 k，则 2n=k(2a+k−1)。两个因子奇偶相反，较小的一项就是长度。每个 n 的奇因子与 2n 除以它所得的偶因子唯一配对，用较小值作为长度后可反解出正整数首项。

## Python 3 实现

```python
class Solution:
    def consecutiveNumbersSum(self, n):
        while n % 2 == 0:
            n //= 2
        d = 3
        ans = 1
        while d * d <= n:
            power = 1
            while n % d == 0:
                n //= d
                power += 1
            ans *= power
            d += 2
        return ans * 2 if n > 1 else ans
```

时间为 O(√n)，辅助空间为 O(1)。

## 边界与验证

单项 n 也是一个合法表示，对应奇因子一。试除后若有剩余质因子，仍要把答案加倍。

本地通过 3 组公开输入和 480 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
