# 509. 斐波那契数

[力扣中国站原题](https://leetcode.cn/problems/fibonacci-number/) · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0501-0600.md)

本次实测优先选用[主实现](solution.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/fibonacci-number/submissions/764053058/)已核对 31/31 个用例。运行时间 49 ms，击败 **56.24%**，内存 18.7 MB，击败 99.93%。 [查看同语言对比](../../官方判题.md)

返回从零开始编号的第 n 个斐波那契数。

## 滚动维护相邻两项

让两个变量始终保存相邻项，每轮同时替换为后一项与两项之和。

## 为什么成立

初始对应第零项和第一项，递推关系保证每次替换都将下标增加一，因此 n 次替换后首变量就是所求。

## Python 3 实现

```python
class Solution:
    def fib(self, n):
        a, b = 0, 1
        for _ in range(n):
            a, b = b, a + b
        return a
```

时间为 O(n)，辅助空间为 O(1)。

## 对照实现 · 沿下标二进制执行斐波那契倍增

维护当前二进制前缀对应的相邻两项，每读入一位先用倍增公式得到两倍下标处的项，再按这一位决定是否前进一步。

若已知第 k 项 a 与第 k 加一项 b，递推式给出第 2k 项为 a 乘以二倍 b 减 a，第 2k 加一项为两项平方和。逐位更新后正好到达目标下标。

时间为 O(log(n+1)) 次算术运算，辅助空间为 O(1)，在题设整数范围内。下标为零时无需执行循环，返回初始值零。

```python
class Solution:
    def fib(self, n):
        a, b = 0, 1
        for i in range(n.bit_length() - 1, -1, -1):
            p = a * (2 * b - a)
            q = a * a + b * b
            a, b = (q, p + q) if n >> i & 1 else (p, q)
        return a
```

## 边界与验证

n 为零时无需迭代。题目上界为 30，无需缓存前面的所有项。

本地通过 3 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

递归 · 记忆化 · 数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
