# 1975. 最大方阵和

[力扣中国站原题](https://leetcode.cn/problems/maximum-matrix-sum/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

每次可将一对相邻元素同时取反，求方阵能达到的最大元素总和。

## 用负号奇偶和最小绝对值计算最大和

先对所有绝对值求和，统计负数个数的奇偶性并记录最小绝对值。奇数个负号时从绝对值和中扣除最小绝对值的两倍。

## 为什么成立

沿任意连接两个位置的路径依次翻转相邻对，中间元素各翻转两次，只有两端改变符号。因此所有负号都可成对消去，剩下的一个可以移到代价最小的位置。

## Python 3 实现

```python
class Solution:
    def maxMatrixSum(self, matrix):
        total = neg = 0
        small = float("inf")
        for row in matrix:
            for x in row:
                v = abs(x)
                total += v
                neg ^= x < 0
                if v < small:
                    small = v
        return total - 2 * small * neg
```

时间为 O(n²)，辅助空间为 O(1)。

## 边界与验证

存在零时即使负号数为奇数，也可以把多出的负号留给零，结果等于绝对值总和。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
