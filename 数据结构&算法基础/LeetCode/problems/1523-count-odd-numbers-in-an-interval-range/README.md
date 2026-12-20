# 1523. 在区间范围内统计奇数数目

[力扣中国站原题](https://leetcode.cn/problems/count-odd-numbers-in-an-interval-range/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

统计非负整数闭区间内的奇数个数。

## 两个奇数前缀计数相减

从零到 high 的奇数个数减去严格小于 low 的非负奇数个数。

## 为什么成立

偶数和紧随其后的奇数组成一对，每对贡献一个奇数。前 high+1 个非负整数中有向下取整的 (high+1)/2 对，前 low 个数同理。

## Python 3 实现

```python
class Solution:
    def countOdds(self, low, high):
        return (high + 1) // 2 - low // 2
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

low 为零时无需额外处理。两个端点相等时根据该数奇偶返回一或零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
