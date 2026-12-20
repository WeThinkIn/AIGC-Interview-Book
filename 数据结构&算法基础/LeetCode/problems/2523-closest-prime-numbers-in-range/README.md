# 2523. 范围内最接近的两个质数

[力扣中国站原题](https://leetcode.cn/problems/closest-prime-numbers-in-range/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

在给定闭区间中找距离最小的一对不同质数，距离相同时选较小者更靠左的一对。

## 筛出范围内的质数后比较相邻间距

用埃氏筛从每个质数的平方开始划掉倍数。再按升序遍历范围内质数，只比较当前质数与前一个质数的差，严格更小时才更新答案。

## 为什么成立

非相邻质数之间必有其他质数，插入中间的质数就能缩短距离，所以最优对必相邻。按升序只保留第一次达到最小差的质数对，自然符合次级要求。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def closestPrimes(self, left, right):
        prime = bytearray(b"\x01") * (right + 1)
        prime[:2] = b"\0\0"
        for i in range(2, isqrt(right) + 1):
            if prime[i]:
                prime[i * i :: i] = bytes((right - i * i) // i + 1)
        prev = -1
        best = right + 1
        ans = [-1, -1]
        for x in range(left, right + 1):
            if not prime[x]:
                continue
            if prev != -1 and x - prev < best:
                ans = [prev, x]
                best = x - prev
                if best <= 2:
                    break
            prev = x
        return ans
```

时间为 O(R log log(R+2))，R 为右端点，辅助空间为 O(R)。

## 边界与验证

只有二和三能相差一，其他相邻质数差至少为二。因此顺序扫描首次遇到不超过二的差就能结束。质数不足两个时返回两个负一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 数论 · 素性测试 · 筛法

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
