# 688. 骑士在棋盘上的概率

[力扣中国站原题](https://leetcode.cn/problems/knight-probability-in-chessboard/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/knight-probability-in-chessboard/submissions/764153317/)已核对 22/22 个用例。运行时间 41 ms，击败 **99.07%**，内存 21.8 MB，击败 59.26%。 [查看同语言对比](../../官方判题.md)

随机走 k 步，求骑士从起点出发始终未离开棋盘的概率。

## 利用正方形对称性合并骑士位置

递归统计合法方向序列数。每次跳到合法位置后，先沿行列翻转到靠近左上角的对称位置，再按主对角线对称合并，缓存后续路径数。

## 为什么成立

旋转和镜像把八种跳法一一映射到八种跳法，不改变存活的后续序列数。每一步都在全部八个方向中等概率选取，总序列数为八的 k 次方。

## Python 3 实现

```python
from functools import cache


class Solution:
    def knightProbability(self, n, k, row, column):
        deltas = (
            (1, 2),
            (1, -2),
            (-1, 2),
            (-1, -2),
            (2, 1),
            (2, -1),
            (-2, 1),
            (-2, -1),
        )

        @cache
        def ways(x, y, left):
            if not left:
                return 1
            total = 0
            for dx, dy in deltas:
                a, b = x + dx, y + dy
                if 0 <= a < n and 0 <= b < n:
                    a, b = min(a, n - 1 - a), min(b, n - 1 - b)
                    total += ways(min(a, b), max(a, b), left - 1)
            return total

        return ways(row, column, k) / (8**k)
```

时间为 O(kn²) 次状态转移，辅助空间为 O(kn²) 个状态。

## 边界与验证

越界的方向直接贡献零，不对剩余方向重新归一化。零步时概率为一。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
