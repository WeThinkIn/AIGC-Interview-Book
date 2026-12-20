# 2133. 检查是否每一行每一列都包含全部整数

[力扣中国站原题](https://leetcode.cn/problems/check-if-every-row-and-column-contains-all-numbers/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

判断一个方阵的每行每列是否都含有从一到 n 的全部整数。

## 逐行逐列检查不同值数量

先逐行转集合检查大小，再用并行迭代得到每列，做相同检查。

## 为什么成立

每条线恰有 n 个位置，题目限定取值在一到 n 之间，恰有 n 种值就等价于每种值各出现一次。

## Python 3 实现

```python
class Solution:
    def checkValid(self, matrix):
        n = len(matrix)
        return all(len(set(row)) == n for row in matrix) and all(
            len(set(col)) == n for col in zip(*matrix)
        )
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

任意一行或一列有重复即可停止。单元素方阵满足条件。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
