# 868. 二进制间距

[力扣中国站原题](https://leetcode.cn/problems/binary-gap/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

找二进制表示中相邻两个一之间最大的下标距离。

## 扫描置位位置并比较相邻下标

从低位开始读取每一位，遇到一就与上一个一的位置做差，再更新最后出现的位置。

## 为什么成立

每对相邻的一都会在较高的那个一出现时被比较，扫描过程中没有跨过其他一。全局最大值因此来自这些差值。

## Python 3 实现

```python
class Solution:
    def binaryGap(self, n):
        best = 0
        last = None
        i = 0
        while n:
            if n & 1:
                if last is not None:
                    best = max(best, i - last)
                last = i
            i += 1
            n >>= 1
        return best
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

距离按下标相减，连续两个一的距离为一。少于两个一时返回零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
