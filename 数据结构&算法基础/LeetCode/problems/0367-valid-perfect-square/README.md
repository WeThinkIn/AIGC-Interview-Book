# 367. 有效的完全平方数

[力扣中国站原题](https://leetcode.cn/problems/valid-perfect-square/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/valid-perfect-square/submissions/764045986/)已核对 72/72 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 18.89%。 [查看同语言对比](../../官方判题.md)

不调用开方库函数，判断正整数是否为完全平方数。

## 牛顿迭代求整数平方根

从输入本身开始，若平方偏大，就用当前值和目标除以当前值的平均数向下取整作为新估计。

## 为什么成立

只要估计的平方大于目标，下一次估计就会严格减小。算术平均数不小于几何平均数，取整后也不会低于目标平方根的下取整，所以最终停在该整数。

## Python 3 实现

```python
class Solution:
    def isPerfectSquare(self, num):
        x = num
        while x * x > num:
            x = (x + num // x) // 2
        return x * x == num
```

时间为 O(log num)，按定宽整数运算计，辅助空间为 O(1)。

## 边界与验证

输入保证为正。用平方相等确认完全平方数，避免浮点误差。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
