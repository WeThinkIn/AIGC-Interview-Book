# 2500. 删除每行中的最大值

[力扣中国站原题](https://leetcode.cn/problems/delete-greatest-value-in-each-row/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

每轮从各行移除一个最大值，把这些被移除元素中的最大值加入得分，求全部轮次总分。

## 行内排序后取各列最大值

分别升序排列每一行，按列取最大值，再将所有列最大值相加。

## 为什么成立

排序后每行第 t 次被移除的值位于倒数第 t 列。同一轮取出的数恰好组成一列，加法顺序不影响结果，因此正序遍历列即可。

## Python 3 实现

```python
class Solution:
    def deleteGreatestValue(self, grid):
        for row in grid:
            row.sort()
        return sum(map(max, zip(*grid)))
```

时间为 O(mn log(n+1))，辅助空间为 O(m + n)，含列迭代器和排序空间。

## 边界与验证

重复的最大值会在不同轮次分别移除。排序会改变每行的原始顺序。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵 · 排序 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
