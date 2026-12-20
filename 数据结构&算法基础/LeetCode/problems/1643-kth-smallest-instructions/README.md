# 1643. 第 K 条最小指令

[力扣中国站原题](https://leetcode.cn/problems/kth-smallest-instructions/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

求从原点只向右和向下到达指定坐标时，指令串按字典序排列的第 k 条路径。

## 用组合数定位下一条路径指令

H 在 V 之前，若下一步向右，剩余所有位置中选择 v 个位置向下，其方案数由组合数给出。比较 k 与这个数量决定下一步。

## 为什么成立

所有相同前缀的路径在字典序中连续出现。选 V 时跳过全部以 H 开头的候选，减去其数量即可在剩余子问题中沿用原始排名。

## Python 3 实现

```python
from math import comb


class Solution:
    def kthSmallestPath(self, destination, k):
        v, h = destination
        out = []
        while v and h:
            count = comb(v + h - 1, v)
            if k <= count:
                out.append("H")
                h -= 1
            else:
                out.append("V")
                v -= 1
                k -= count
        return "".join(out) + "H" * h + "V" * v
```

时间为 O(m+n) 次组合数求值，行列数受题设限制，辅助空间为 O(m+n)，含结果缓冲。

## 边界与验证

仅剩一个方向时余下指令唯一。目标坐标先给行再给列，分别对应 V 和 H。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 动态规划 · 组合数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
