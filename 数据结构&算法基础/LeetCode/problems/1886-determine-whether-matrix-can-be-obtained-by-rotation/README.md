# 1886. 判断矩阵经轮转后是否一致

[力扣中国站原题](https://leetcode.cn/problems/determine-whether-matrix-can-be-obtained-by-rotation/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

判断一个方阵经过若干次九十度旋转后能否与目标相同。

## 逐次旋转并比较四个方向

先比较当前方向，再将行逆序并转置，得到顺时针旋转九十度的矩阵。共比较四次。

## 为什么成立

逆序行再转置把坐标 (i,j) 映射为 (j,n−1−i)。连续旋转四次回到原图，因此四个方向涵盖所有可能结果。

## Python 3 实现

```python
class Solution:
    def findRotation(self, mat, target):
        a = mat
        for _ in range(4):
            if a == target:
                return True
            a = [list(row) for row in zip(*a[::-1])]
        return False
```

时间为 O(n²)，辅助空间为 O(n²)。

## 边界与验证

允许零次旋转。逐行转换回列表，确保与目标的行类型一致。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
