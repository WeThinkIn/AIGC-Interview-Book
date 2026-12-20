# 54. 螺旋矩阵

[中国站原题](https://leetcode.cn/problems/spiral-matrix/) · 矩阵 · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [题单](../../README.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/spiral-matrix/submissions/764031627/)已核对 27/27 个用例。运行时间 0 ms，击败 **100.00%**，内存 18.9 MB，击败 99.49%。 [查看同语言对比](../../官方判题.md)

按顺时针螺旋次序读出矩阵中的所有元素。

## 沿四条边走完一圈再收紧边界

当前未访问区域由上下左右四个边界描述。每走完一条边，马上把它从未访问区域中排除。底边和左边只在仍有对应行或列时读取。

## 为什么成立

每次收缩都精确删除已经输出的一行或一列，未访问区域始终为矩形。边界交叉后矩形为空，每格恰好出现一次。

## Python 3

```python
class Solution:
    def spiralOrder(self, matrix: list[list[int]]) -> list[int]:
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

## 对照实现 · 按行批量写入螺旋层

上下两条横边使用切片批量写入，左右两条竖边逐行访问。用左闭右开边界表示尚未访问的矩形。

每读完一条边就移除它，后续访问不会经过已经输出的角点。剩一行或一列时直接结束。

时间为 O(mn)，辅助空间为 O(n)。横向切片需要临时存放一行。若需要常数辅助空间，应保留逐项写入的主实现。

```python
class Solution:
    def spiralOrder(self, matrix):
        out = []
        top, left = 0, 0
        bottom, right = len(matrix), len(matrix[0])
        while top < bottom and left < right:
            out.extend(matrix[top][left:right])
            top += 1
            if top == bottom:
                break
            right -= 1
            for i in range(top, bottom):
                out.append(matrix[i][right])
            if left == right:
                break
            bottom -= 1
            out.extend(matrix[bottom][left:right][::-1])
            for i in range(bottom - 1, top - 1, -1):
                out.append(matrix[i][left])
            left += 1
        return out
```

## 边界与验证

最后一圈只剩一行时，如果无条件走回底边，就会重复输出这一行。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 矩阵置零](../0073-set-matrix-zeroes/README.md) · [下一题 · 旋转图像](../0048-rotate-image/README.md)
