# 832. 翻转图像

[力扣中国站原题](https://leetcode.cn/problems/flipping-an-image/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

将二值矩阵每行左右翻转，再将每个像素的零一值互换。

## 逆序读取每行并同步翻转颜色

按原有行序遍历，反向读取每一行的元素，用一减去原值得到新的二值。

## 为什么成立

输出位置对应原行中关于中点对称的列，且其值恰为原值的补数，正好同时完成两步变换。

## Python 3 实现

```python
class Solution:
    def flipAndInvertImage(self, image):
        return [[1 - x for x in reversed(row)] for row in image]
```

时间为 O(n²)，辅助空间为 O(1)，不计输出矩阵。

## 边界与验证

奇数长度行的中间像素位置不变，但仍然需要反色。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 双指针 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
