# 546. 移除盒子

[力扣中国站原题](https://leetcode.cn/problems/remove-boxes/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/remove-boxes/submissions/764054463/)已核对 63/63 个用例。运行时间 398 ms，击败 **94.00%**，内存 36.4 MB，击败 56.00%。 [查看同语言对比](../../官方判题.md)

连续移除同色盒子获得数量平方的分数，求最高总分。

## 压缩同色段并记忆右侧附加数量

先合并相邻同色盒子，串起同种颜色的前驱段。区间状态还保留将来能和右端一起移除的额外个数。枚举直接移除右端，或先清空它和某个同色段之间的区间。

## 为什么成立

同色相邻盒子不必拆开，合并消除的平方和收益至少和分开一样。右端若要并入更早的同色段，两者之间必须先全清空。枚举它首先并到哪一段就覆盖了所有有用的保留方案。

## Python 3 实现

```python
from functools import cache
from itertools import groupby


class Solution:
    def removeBoxes(self, boxes):
        sizes, prior, last = [], [], {}
        for color, run in groupby(boxes):
            prior.append(last.get(color, -1))
            last[color] = len(sizes)
            sizes.append(sum(1 for _ in run))

        @cache
        def best(i, j, extra):
            if i > j:
                return 0
            count = sizes[j] + extra
            ans = best(i, j - 1, 0) + count * count
            p = prior[j]
            while p >= i:
                ans = max(ans, best(p + 1, j - 1, 0) + best(i, p, count))
                p = prior[p]
            return ans

        return best(0, len(sizes) - 1, 0)
```

时间为 O(n⁴) 最坏，辅助空间为 O(n³) 最坏。

## 边界与验证

只有保留右端时才把额外数量转交同色段；中间独立清空的区间没有附加盒子。

本地通过 3 组公开输入和 22 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

记忆化 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
