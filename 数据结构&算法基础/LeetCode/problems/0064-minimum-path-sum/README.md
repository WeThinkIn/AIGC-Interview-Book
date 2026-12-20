# 64. 最小路径和

[中国站原题](https://leetcode.cn/problems/minimum-path-sum/) · 多维动态规划 · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [题单](../../README.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/minimum-path-sum/submissions/764032129/)已核对 66/66 个用例。运行时间 5 ms，击败 **96.14%**，内存 21 MB，击败 84.16%。 [查看同语言对比](../../官方判题.md)

从左上角出发，只能向右或向下，求到达右下角的最小路径和。

## 把到达每个格子的最低代价写回网格

按从上到下、从左到右的顺序更新。内部格把原值加到上方与左方累计代价中的较小者上。首行只能从左来，首列只能从上来。

## 为什么成立

进入任意格子的最后一步必来自上方或左方。两者都在当前格之前计算完成，采用其中较小的最优前缀就能得到当前格的最小总和。

## Python 3

```python
class Solution:
    def minPathSum(self, grid):
        for i, row in enumerate(grid):
            for j in range(len(row)):
                if i and j:
                    row[j] += min(grid[i - 1][j], row[j - 1])
                elif i:
                    row[j] += grid[i - 1][j]
                elif j:
                    row[j] += row[j - 1]
        return grid[-1][-1]
```

时间为 O(mn)，辅助空间为 O(1)。

## 对照实现 · 预处理首行首列后就地更新路径代价

先把首行改成前缀和，每进入下一行先更新第一列。内层循环只需取已经计算好的上方和左方代价中的较小者。

首行和首列都只有唯一前驱。其余位置的最优路径只能从上方或左侧到达，两个前驱都是先前已经计算的最优解。

时间为 O(mn)，辅助空间为 O(1)。该写法不保留原网格内容，使用上一行的引用代替反复访问外层列表。

```python
class Solution:
    def minPathSum(self, grid):
        prev = grid[0]
        for i in range(1, len(prev)):
            prev[i] += prev[i - 1]
        for j in range(1, len(grid)):
            row = grid[j]
            row[0] += prev[0]
            for i in range(1, len(row)):
                up = prev[i]
                left = row[i - 1]
                row[i] += up if up < left else left
            prev = row
        return prev[-1]
```

## 边界与验证

起点值只能计入一次。此写法会覆盖网格，若调用方要保留原数据，可用一行滚动数组替代。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 不同路径](../0062-unique-paths/README.md) · [下一题 · 最长回文子串](../0005-longest-palindromic-substring/README.md)
