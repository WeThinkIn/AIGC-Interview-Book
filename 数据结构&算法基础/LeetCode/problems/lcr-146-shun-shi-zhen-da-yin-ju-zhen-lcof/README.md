# LCR 146. 螺旋遍历二维数组

[力扣中国站原题](https://leetcode.cn/problems/shun-shi-zhen-da-yin-ju-zhen-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

按顺时针螺旋次序读出矩阵中的所有元素。

## 沿四条边走完一圈再收紧边界

当前未访问区域由上下左右四个边界描述。每走完一条边，马上把它从未访问区域中排除。底边和左边只在仍有对应行或列时读取。

## 为什么成立

每次收缩都精确删除已经输出的一行或一列，未访问区域始终为矩形。边界交叉后矩形为空，每格恰好出现一次。

## Python 3 实现

```python
class Solution:
    def spiralArray(self, matrix: list[list[int]]) -> list[int]:
        if not matrix or not matrix[0]:
            return []
        result = []
        top, bottom = 0, len(matrix) - 1
        left, right = 0, len(matrix[0]) - 1
        while top <= bottom and left <= right:
            for j in range(left, right + 1):
                result.append(matrix[top][j])
            top += 1
            for i in range(top, bottom + 1):
                result.append(matrix[i][right])
            right -= 1
            if top <= bottom:
                for j in range(right, left - 1, -1):
                    result.append(matrix[bottom][j])
                bottom -= 1
            if left <= right:
                for i in range(bottom, top - 1, -1):
                    result.append(matrix[i][left])
                left += 1
        return result
```

时间为 O(mn)，辅助空间为 O(1) 不含输出。

## 边界与验证

最后一圈只剩一行时，如果无条件走回底边，就会重复输出这一行。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
