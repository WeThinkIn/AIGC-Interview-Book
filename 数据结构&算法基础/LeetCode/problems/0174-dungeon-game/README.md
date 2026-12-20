# 174. 地下城游戏

[力扣中国站原题](https://leetcode.cn/problems/dungeon-game/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/dungeon-game/submissions/764039154/)已核对 46/46 个用例。运行时间 2 ms，击败 **88.55%**，内存 19.6 MB，击败 99.24%。 [查看同语言对比](../../官方判题.md)

骑士只能右移或下移，途经各格后生命值始终为正。求所需的最小初始值。

## 从终点倒推入格所需生命值

由右下角向左上角扫描，取右方与下方所需生命值的较小者，减去本格带来的变化，再与 1 取较大值。

## 为什么成立

进入下一格前只需满足一条可行路线的最低需求。抵消当前格的影响后得到入格下界，同时入格前至少存活。选择对应路线可达到这个下界。

## Python 3 实现

```python
class Solution:
    def calculateMinimumHP(self, dungeon):
        n = len(dungeon[0])
        need = [float("inf")] * (n + 1)
        need[n - 1] = 1
        for row in reversed(dungeon):
            for j in range(n - 1, -1, -1):
                value = min(need[j], need[j + 1]) - row[j]
                need[j] = max(1, value)
        return need[0]
```

时间为 O(mn)，辅助空间为 O(n)，n 为列数。

## 边界与验证

终点后只需剩一滴血，其他越界方向设为无穷大。滚动数组须从右向左更新。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 动态规划 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
