# 1267. 统计参与通信的服务器

[力扣中国站原题](https://leetcode.cn/problems/count-servers-that-communicate/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

同一行或同一列的服务器可以互相通信，求至少有一个通信对象的服务器数。

## 统计行列中的服务器数量

先分别计算每行与每列的一值总数，再检查每台服务器所在行或列是否还有另一台。

## 为什么成立

一台服务器在两个方向的计数中都含有自己。至少一个方向计数大于一恰好表示存在其他可通信对象。

## Python 3 实现

```python
class Solution:
    def countServers(self, grid):
        rows = list(map(sum, grid))
        cols = list(map(sum, zip(*grid)))
        return sum(
            1
            for i, row in enumerate(grid)
            for j, x in enumerate(row)
            if x and (rows[i] > 1 or cols[j] > 1)
        )
```

时间为 O(mn)，辅助空间为 O(m+n)。

## 边界与验证

行和列都满足的服务器也只能计一次。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
