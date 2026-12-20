# 1738. 找出第 K 大的异或坐标值

[力扣中国站原题](https://leetcode.cn/problems/find-kth-largest-xor-coordinate-value/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

求所有左上角前缀矩形异或值中按重数排列的第 k 大值。

## 原地计算前缀异或并分两段定位排名

滚动维护每列上一行的矩形异或，与当前行前缀异或合并后写回。先按高十位计数定位目标桶，再扫描矩阵统计该桶内的低十位。

## 为什么成立

前一行的矩形与当前行的前缀不重叠，合起来正是新矩形。所有输入小于二的二十次方，异或不会出现更高位。高位较大的桶全排在前面，扣除后再比较低位便确定排名。

## Python 3 实现

```python
class Solution:
    def kthLargestValue(self, matrix, k):
        high = [0] * 1024
        prev = [0] * len(matrix[0])
        for row in matrix:
            x = 0
            for j, a in enumerate(row):
                x ^= a
                prev[j] ^= x
                row[j] = prev[j]
                high[prev[j] >> 10] += 1
        for b in range(1023, -1, -1):
            if k <= high[b]:
                break
            k -= high[b]
        low = [0] * 1024
        for row in matrix:
            for x in row:
                if x >> 10 == b:
                    low[x & 1023] += 1
        for x in range(1023, -1, -1):
            k -= low[x]
            if k <= 0:
                return (b << 10) + x
```

时间为 O(mn+2¹⁰)，辅助空间为 O(n+2¹⁰)，复用输入矩阵。

## 边界与验证

同值坐标按出现次数计入。实现会覆盖矩阵，若还需原数据应先逐行复制。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 分治 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
