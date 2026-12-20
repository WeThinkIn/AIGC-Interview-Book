# 970. 强整数

[力扣中国站原题](https://leetcode.cn/problems/powerful-integers/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

返回不超过上界 B 且可写成两种给定底数的非负整数次幂之和的所有不同数。

## 成对枚举受上界约束的幂

两个幂都从一开始逐次乘底数。内层和超过上界就停止，结果用集合去重。

## 为什么成立

两项均为正数，合法幂一定严格小于上界。每个底数生成的不同幂单调增加，所以一旦越界，后续组合都无效。

## Python 3 实现

```python
class Solution:
    def powerfulIntegers(self, x, y, bound):
        def powers(a):
            v = 1
            while v < bound:
                yield v
                if a == 1:
                    break
                v *= a

        ans = set()
        for a in powers(x):
            for b in powers(y):
                if a + b > bound:
                    break
                ans.add(a + b)
        return list(ans)
```

时间为 O((1+log(B+1))²)，辅助空间为 O(r)，r 为不同结果数。

## 边界与验证

底数为一只能生成一次，否则循环不会结束。上界小于二时结果为空。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 数学 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
