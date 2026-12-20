# 1337. 矩阵中战斗力最弱的 K 行

[力扣中国站原题](https://leetcode.cn/problems/the-k-weakest-rows-in-a-matrix/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

按每行开头连续士兵数量从少到多取前 k 个行号，数量相同时行号小的优先。

## 二分每行首零位置后取最小的 k 行

利用每行先一后零的性质二分首个零，排序键由该位置及行号组成。用有界堆保留最小的 k 项。

## 为什么成立

首个零之前全是一，位置即士兵数。按计数和行号组成的键取最小值，能同时满足主次排序要求。

## Python 3 实现

```python
from heapq import nsmallest


class Solution:
    def kWeakestRows(self, mat, k):
        def size(i):
            row = mat[i]
            lo, hi = 0, len(row)
            while lo < hi:
                mid = (lo + hi) // 2
                if row[mid]:
                    lo = mid + 1
                else:
                    hi = mid
            return lo, i

        return nsmallest(k, range(len(mat)), key=size)
```

时间为 O(m(log(n+1)+log(k+1)))，辅助空间为 O(k)。

## 边界与验证

全一行的边界在行末之后，数量为列数。全零行的边界是零。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 矩阵 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
