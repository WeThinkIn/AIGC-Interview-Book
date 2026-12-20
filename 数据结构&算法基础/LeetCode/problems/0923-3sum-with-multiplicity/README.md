# 923. 三数之和的多种可能

[力扣中国站原题](https://leetcode.cn/problems/3sum-with-multiplicity/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

统计三个递增下标对应的元素和等于目标的方案数。

## 按数值有序枚举并组合选取下标

统计各种数值的频次，枚举最小和中间值后推导最大值。按三个数是否相同，使用频次乘法或组合数。

## 为什么成立

每组下标唯一对应一个排序后的数值三元组。等值位置无须区分挑选顺序，选好下标集合后按下标排列只有一种方式。

## Python 3 实现

```python
from collections import Counter
from math import comb


class Solution:
    def threeSumMulti(self, arr, target):
        count = Counter(arr)
        values = sorted(count)
        ans = 0
        for i, x in enumerate(values):
            if x * 3 > target:
                break
            for j in range(i, len(values)):
                y = values[j]
                z = target - x - y
                if z < y:
                    break
                if z not in count:
                    continue
                if x == z:
                    ans += comb(count[x], 3)
                elif x == y:
                    ans += comb(count[x], 2) * count[z]
                elif y == z:
                    ans += count[x] * comb(count[y], 2)
                else:
                    ans += count[x] * count[y] * count[z]
        return ans % 1000000007
```

时间为 O(n+u²)，辅助空间为 O(u)。

## 边界与验证

u 为不同值个数，最多 101。三者相同时必须从同一种值中选择三个不同位置。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 双指针 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
