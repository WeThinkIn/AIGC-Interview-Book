# 2326. 螺旋矩阵 IV

[力扣中国站原题](https://leetcode.cn/problems/spiral-matrix-iv/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

依次把链表值按顺时针螺旋写入指定尺寸矩阵，未写到的位置保持负一。

## 把未填写标记兼作螺旋遍历边界

矩阵初始全为负一，从左上向右开始。每次写入后检查前方格子，若越界或已写过，就把方向顺时针转九十度。

## 为什么成立

最外圈依次走完上、右、下、左四条边后，已填写部分成为下一圈的外边界。相同转向规则逐层进入内部，链表顺序与题目要求的螺旋次序一致。

## Python 3 实现

```python
class Solution:
    def spiralMatrix(self, m, n, head):
        out = [[-1] * n for _ in range(m)]
        i = j = dr = 0
        dc = 1
        while head:
            out[i][j] = head.val
            head = head.next
            x, y = i + dr, j + dc
            if not (0 <= x < m and 0 <= y < n and out[x][y] == -1):
                dr, dc = dc, -dr
            i += dr
            j += dc
        return out
```

时间为 O(mn)，辅助空间为 O(1)，不计输出矩阵。

## 边界与验证

节点值非负，负一可以安全作为空位标记。链表耗尽后立即停下，只有一行或一列时也适用。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 链表 · 矩阵 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
