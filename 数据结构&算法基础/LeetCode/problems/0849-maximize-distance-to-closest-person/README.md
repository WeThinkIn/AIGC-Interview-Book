# 849. 到最近的人的最大距离

[力扣中国站原题](https://leetcode.cn/problems/maximize-distance-to-closest-person/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

在空座位中选择一个，让自己与最近已有乘客的距离尽可能大。

## 分别计算两端与内部空位的最远距离

扫描有人就座的下标，首个座位之前的最大距离直接取其下标，两个有人位置之间的最佳距离为下标差的一半向下取整。最后补上末端空位。

## 为什么成立

内部空段受到左右两端共同限制，离较近一侧最远的位置在中间。两侧的空段只受一边限制，最外端最好。

## Python 3 实现

```python
class Solution:
    def maxDistToClosest(self, seats):
        last = -1
        best = 0
        for i, v in enumerate(seats):
            if v:
                best = max(best, i if last < 0 else (i - last) // 2)
                last = i
        return max(best, len(seats) - 1 - last)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

末尾空段在遍历中没有右边界，需要独立结算。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
