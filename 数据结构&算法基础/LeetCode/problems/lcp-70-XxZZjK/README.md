# LCP 70. 沙地治理

[力扣中国站原题](https://leetcode.cn/problems/XxZZjK/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

边长为 n 的三角形被分为 n² 个小三角形。某块沙地有两个已变绿的邻居就能自行变绿，求最少的初始种植位置。

## 按四行循环布点，用边数证明达到下界

顶点 (1,1) 必选。自底向上每四行循环一次，先选全部奇数列，上一行只选第二列，再上一行选除第一列以外的奇数列，再上一行只选第一列。

## 为什么成立

底行奇数列会填满相邻偶数列。上方一行的奇数列都有下方支撑，从第二列可以向两侧推进。再上方两行由第一列的支撑补齐缺口，并利用上方已填满的整行继续推进。小三角形之间共有 3n(n−1)/2 条边，每个非初始格至少消耗两条朝向它的边，故至少需要向上取整的 n(n+3)/4 个初始格。按四行求和恰好达到这个数。

## Python 3 实现

```python
class Solution:
    def sandyLandManagement(self, size):
        starts = [[1, 1]]
        for i in range(size, 1, -1):
            kind = (size - i) % 4
            if kind == 0:
                starts.extend([i, j] for j in range(1, 2 * i, 2))
            elif kind == 1:
                starts.append([i, 2])
            elif kind == 2:
                starts.extend([i, j] for j in range(3, 2 * i, 2))
            else:
                starts.append([i, 1])
        return starts
```

时间为 O(n²)，辅助空间为 O(1) 不含输出。

## 边界与验证

三个角都只有一个邻居，必然需要先种。最上方不足四行时仍按当前循环位置取点，最后单独保留顶点。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
