# 1893. 检查是否区域内所有整数都被覆盖

[力扣中国站原题](https://leetcode.cn/problems/check-if-all-the-integers-in-a-range-are-covered/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

判断给定的若干闭区间是否完全覆盖指定范围内的每个整数。

## 用整数位集标记区间覆盖情况

为每个区间构造长度等于其整数个数的一串二进制一，移动到区间起点后并入总掩码。最后截取待查区间的各位。

## 为什么成立

一个整数对应的位为一当且仅当至少有一个区间覆盖它。截取后的结果若恰好全为一，就没有遗漏任何整数。

## Python 3 实现

```python
class Solution:
    def isCovered(self, ranges, left, right):
        mask = 0
        for a, b in ranges:
            mask |= ((1 << (b - a + 1)) - 1) << a
        span = (1 << (right - left + 1)) - 1
        return (mask >> left) & span == span
```

时间为 O(n)，题设至多 51 位，辅助空间为 O(1)。

## 边界与验证

两个端点都要计入区间长度。单点区间对应一个置位。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
