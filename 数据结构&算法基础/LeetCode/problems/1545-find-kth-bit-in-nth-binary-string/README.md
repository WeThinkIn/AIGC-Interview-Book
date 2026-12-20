# 1545. 找出第 N 个二进制字符串中的第 K 位

[力扣中国站原题](https://leetcode.cn/problems/find-kth-bit-in-nth-binary-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

递归字符串由前一层、字符一以及前一层取反后反转组成，求第 n 层第 k 位。

## 镜像定位并累计取反标志

判断 k 位于左半、中点还是右半。落在右半时将下标镜像回左半，并翻转累计标志，之后进入上一层。

## 为什么成立

右半字符对应前一层镜像位置的反值。每次映射后实际目标值与当前位置只差累计标志记录的奇偶次取反，遇到中点或基础层即可还原。

## Python 3 实现

```python
class Solution:
    def findKthBit(self, n, k):
        flip = 0
        while n > 1:
            mid = 1 << (n - 1)
            if k == mid:
                return str(1 ^ flip)
            if k > mid:
                k = 2 * mid - k
                flip ^= 1
            n -= 1
        return str(flip)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

下标从一开始。中点原值为一，第一层唯一字符原值为零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

递归 · 字符串 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
