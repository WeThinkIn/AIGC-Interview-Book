# 1310. 子数组异或查询

[力扣中国站原题](https://leetcode.cn/problems/xor-queries-of-a-subarray/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

回答若干闭区间内所有整数的异或值。

## 用前缀异或消去公共部分

保存前 i 个元素的异或值，查询时把截至右端点的前缀与左端点之前的前缀异或。

## 为什么成立

相同整数异或两次等于零，左右两个前缀的公共部分完全抵消，恰好留下指定区间。

## Python 3 实现

```python
from itertools import accumulate
from operator import xor


class Solution:
    def xorQueries(self, arr, queries):
        prefix = list(accumulate(arr, xor, initial=0))
        return [prefix[r + 1] ^ prefix[l] for l, r in queries]
```

时间为 O(n+q)，辅助空间为 O(n)，不含输出。

## 边界与验证

左端点为零时使用空前缀，右端点是包含在查询中的。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
