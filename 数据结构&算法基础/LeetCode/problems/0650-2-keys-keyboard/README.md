# 650. 两个键的键盘

[力扣中国站原题](https://leetcode.cn/problems/2-keys-keyboard/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/2-keys-keyboard/submissions/764151110/)已核对 126/126 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 89.66%。 [查看同语言对比](../../官方判题.md)

从一个字符出发，只用全选复制和粘贴得到 n 个相同字符，求最少操作数。

## 分解复制粘贴阶段的长度倍数

把一次复制及紧随的粘贴归为一个阶段。若一段令字符数变为原来的 d 倍，就恰好花 d 次操作。因此分解 n 并把质因子按重数求和。

## 为什么成立

总倍数是各段倍数的乘积。合数倍数 ab 拆成 a 和 b 两段后，a+b 不超过 ab，所以拆成全部质因子一定不劣。

## Python 3 实现

```python
class Solution:
    def minSteps(self, n):
        steps = 0
        d = 2
        while d * d <= n:
            while n % d == 0:
                steps += d
                n //= d
            d += 1
        return steps + (n if n > 1 else 0)
```

时间为 O(√n)，辅助空间为 O(1)。

## 边界与验证

n 为一时无需操作。试除后大于一的剩余值也是一个质因子。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
