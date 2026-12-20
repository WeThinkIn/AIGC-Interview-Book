# 2413. 最小偶倍数

[力扣中国站原题](https://leetcode.cn/problems/smallest-even-multiple/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

求能同时被二和给定正整数整除的最小正整数。

## 按奇偶性确定最小公倍数

若原数是偶数就直接返回，否则返回其二倍。

## 为什么成立

最小候选必须是原数的正倍数。原数为偶数时第一倍已经合格，为奇数时第一倍不满足而第二倍满足。

## Python 3 实现

```python
class Solution:
    def smallestEvenMultiple(self, n):
        return n if n % 2 == 0 else n * 2
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

当原数为一时最小偶倍数是二。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 数论

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
