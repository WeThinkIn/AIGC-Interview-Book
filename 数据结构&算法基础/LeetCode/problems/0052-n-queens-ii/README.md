# 52. N 皇后 II

[力扣中国站原题](https://leetcode.cn/problems/n-queens-ii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/n-queens-ii/submissions/764034720/)已核对 9/9 个用例。运行时间 1 ms，击败 **97.19%**，内存 19 MB，击败 89.02%。 [查看同语言对比](../../官方判题.md)

只统计 n 皇后的有效摆法数量，无需输出棋盘。

## 按第一行的镜像关系减少搜索

三个整数记录已经使用的列及下一行受威胁的两类斜线。首行只枚举左半部分，各分支解数乘二。奇数列时单独枚举首行中点。

## 为什么成立

沿棋盘竖直中线做镜像，会把首行靠左的方案一一对应到首行靠右的方案。中间列映射回自身，完整搜索一次就够了。

## Python 3 实现

```python
class Solution:
    def totalNQueens(self, n: int) -> int:
        mask = (1 << n) - 1

        def count(columns, left, right):
            if columns == mask:
                return 1
            available = mask & ~(columns | left | right)
            total = 0
            while available:
                bit = available & -available
                available ^= bit
                total += count(columns | bit, (left | bit) << 1, (right | bit) >> 1)
            return total

        total = 0
        for col in range(n // 2):
            bit = 1 << col
            total += count(bit, bit << 1, bit >> 1)
        total *= 2
        if n & 1:
            mid = 1 << (n // 2)
            total += count(mid, mid << 1, mid >> 1)
        return total
```

时间为 O(n!) 上界，辅助空间为 O(n)。

## 边界与验证

n 为 1 时左半部分为空，答案完全来自中点分支。位掩码复杂度按题设的小整数范围计。

本地通过 2 组公开输入和 9 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

回溯 · X 算法

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
