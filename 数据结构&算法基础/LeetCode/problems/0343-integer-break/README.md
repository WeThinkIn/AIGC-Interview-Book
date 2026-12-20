# 343. 整数拆分

[力扣中国站原题](https://leetcode.cn/problems/integer-break/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/integer-break/submissions/764045335/)已核对 50/50 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 41.81%。 [查看同语言对比](../../官方判题.md)

将正整数拆成至少两个正整数之和，使各项乘积最大。

## 优先拆成多个三，余一时改成两个二

长度至少为五时先切出三。余下长度恰为四时保留四或切成两个二。按除以三的余数计算三的数量和最后的乘数。

## 为什么成立

对 x 至少为五，有 3(x−3)>x。长度为一会降低乘积，三个二也不如两个三，因此最优划分只需若干个三和至多两个二。

## Python 3 实现

```python
class Solution:
    def integerBreak(self, bamboo_len):
        if bamboo_len <= 3:
            return bamboo_len - 1
        q, r = divmod(bamboo_len, 3)
        return 3 ** (q - (r == 1)) * (1, 4, 2)[r]
```

时间为 题设整数范围内 O(log n)，辅助空间为 题设范围内 O(1)。

## 边界与验证

输入二和三时必须继续拆分，分别返回一和二。拆分更大的数时不要留下单独的一。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
