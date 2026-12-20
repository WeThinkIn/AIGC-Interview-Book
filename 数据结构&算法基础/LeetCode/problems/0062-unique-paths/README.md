# 62. 不同路径

[中国站原题](https://leetcode.cn/problems/unique-paths/) · 多维动态规划 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/unique-paths/submissions/764030866/)已核对 70/70 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 58.29%。 [查看同语言对比](../../官方判题.md)

从 m×n 网格左上角走到右下角，每步只能向下或向右，求不同路径总数。

## 选择向下移动出现在哪些步

每条路径都需要 m−1 步向下和 n−1 步向右。只要在总共 m+n−2 个位置中选出向下的步，其余位置就确定为向右。直接调用精确整数的组合数函数。

## 为什么成立

移动序列唯一决定一条路径，每条合法路径也给出唯一的选择集合，因此总数就是 C(m+n−2,m−1)。可以选择两种方向中较少的一种来计算。

## Python 3

```python
from math import comb


class Solution:
    def uniquePaths(self, m, n):
        return comb(m + n - 2, m - 1)
```

时间为 O(min(m,n)) 次乘除的组合数上界，辅助空间为 O(1) 个计数变量。

## 边界与验证

单行或单列都只有一条路径。若扩展到含障碍网格，移动序列可能穿过障碍，组合数公式就不再适用。大整数运算成本还取决于位数。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 最长有效括号](../0032-longest-valid-parentheses/README.md) · [下一题 · 最小路径和](../0064-minimum-path-sum/README.md)
