# 888. 公平的糖果交换

[力扣中国站原题](https://leetcode.cn/problems/fair-candy-swap/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

双方各交换一盒糖果，使交换后的糖果总数相同。

## 由总量之差反推交换对象

设双方总数分别为 A、B，给出的盒子分别有 x、y 颗。把第二家的盒子大小放进集合，遍历第一家的盒子并直接查需要的 y。

## 为什么成立

等量要求 A−x+y=B−y+x，整理得到 x−y=(A−B)/2。因此只要查到另一盒就能保证交换后相等，而且任何合法解都会被这样的查找覆盖。

## Python 3 实现

```python
class Solution:
    def fairCandySwap(self, aliceSizes, bobSizes):
        delta = (sum(aliceSizes) - sum(bobSizes)) // 2
        owned = set(bobSizes)
        for x in aliceSizes:
            if x - delta in owned:
                return [x, x - delta]
```

时间为 O(n+m) 期望，辅助空间为 O(m)。

## 边界与验证

题目保证存在答案，差值一定为偶数。返回顺序与双方的输入顺序保持一致。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 二分查找 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
