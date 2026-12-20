# 120. 三角形最小路径和

[力扣中国站原题](https://leetcode.cn/problems/triangle/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/triangle/submissions/764037290/)已核对 46/46 个用例。运行时间 2 ms，击败 **78.62%**，内存 19.9 MB，击败 70.02%。 [查看同语言对比](../../官方判题.md)

每一步只能沿三角形中相邻的两个下方位置移动，求从顶到底的最小路径和。

## 从底边向上合并两个后继的最小代价

把最底一排视为已知的后缀代价。从倒数第二排开始，把每个位置与其下方两个候选中较小的累积值相加。

## 为什么成立

固定当前位置后，所有合法路径必向下方的两个后继之一移动。两边后缀都已经最优，取较小者得到经过当前位置的最优值。

## Python 3 实现

```python
class Solution:
    def minimumTotal(self, triangle):
        for i in range(len(triangle) - 2, -1, -1):
            below = triangle[i + 1]
            for j in range(i + 1):
                triangle[i][j] += min(below[j], below[j + 1])
        return triangle[0][0]
```

时间为 O(n²)，辅助空间为 O(1)。

## 边界与验证

n 是行数。原地计算会改变三角形内容，若要保留输入，可以另用一行数组。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
