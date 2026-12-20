# LCR 072. x 的平方根

[力扣中国站原题](https://leetcode.cn/problems/jJ0w9p/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

不使用幂函数，求非负整数平方根的向下取整。

## 从平方根上界做整数牛顿迭代

利用二进制位数选一个不小于真实平方根的二次幂。把当前估计 r 与 x 整除 r 的商取整数平均，直到估计不再下降。

## 为什么成立

当 r 大于真实平方根时，下一步严格下降。算术平均不小于几何平均，取整后仍不小于真实平方根的下取整。因此首次无法下降时就得到答案。

## Python 3 实现

```python
class Solution:
    def mySqrt(self, x: int) -> int:
        if x < 2:
            return x
        root = 1 << ((x.bit_length() + 1) // 2)
        while True:
            next_root = (root + x // root) // 2
            if next_root >= root:
                return root
            root = next_root
```

时间为 O(log log(x+2) + 1) 次迭代，辅助空间为 O(1) 个整数。

## 边界与验证

0 与 1 直接返回。对非完全平方数，若只检查相邻两次是否相等，可能在两个整数之间反复跳动。

本地通过 2 组公开输入和 111 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
