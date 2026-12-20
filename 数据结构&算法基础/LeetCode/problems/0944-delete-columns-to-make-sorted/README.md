# 944. 删列造序

[力扣中国站原题](https://leetcode.cn/problems/delete-columns-to-make-sorted/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

删除所有未按从上到下非递减排列的列，求删除列数。

## 按列检查相邻行是否逆序

把 m 行等长字符串按列打包，逐列查找第一个相邻逆序对，累计有逆序的列数。

## 为什么成立

一列非递减等价于所有相邻元素均非递减。删去其他列不会改变这一列的先后顺序，所以每个坏列都必须独立删除。

## Python 3 实现

```python
class Solution:
    def minDeletionSize(self, strs):
        return sum(any(a > b for a, b in zip(col, col[1:])) for col in zip(*strs))
```

时间为 O(mn)，辅助空间为 O(m)。

## 边界与验证

一列中即使有多处逆序也只删除一次。单行无需删除。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串 · 最长上升子序列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
