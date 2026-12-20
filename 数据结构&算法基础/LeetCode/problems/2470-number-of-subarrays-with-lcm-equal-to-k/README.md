# 2470. 最小公倍数等于 K 的子数组数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-subarrays-with-lcm-equal-to-k/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

统计最小公倍数等于 k 的非空连续子数组。

## 合并最小公倍数相同的后缀

只保留全部元素都能整除 k 的后缀。读入一个新值时，把历史后缀的最小公倍数与新值再求最小公倍数，按结果累加数量，并加入新的单元素后缀。

## 为什么成立

若某个值不能整除 k，包含它的区间一定不合格。其余后缀的最小公倍数都是 k 的因数，扩展时每次严格增加至少翻倍，因此不同结果至多对数种，合并相同状态不改变总数。

## Python 3 实现

```python
from math import lcm


class Solution:
    def subarrayLCM(self, nums, k):
        dp = {}
        total = 0
        for x in nums:
            if k % x:
                dp = {}
                continue
            nxt = {x: 1}
            for y, count in dp.items():
                v = lcm(x, y)
                nxt[v] = nxt.get(v, 0) + count
            dp = nxt
            total += dp.get(k, 0)
        return total
```

时间为 O(n log²(k+1))，辅助空间为 O(log(k+1))。

## 边界与验证

出现 k 本身时单项即合法。计数表要每轮重建，避免把旧后缀当作仍在当前位置结束。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 数论

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
