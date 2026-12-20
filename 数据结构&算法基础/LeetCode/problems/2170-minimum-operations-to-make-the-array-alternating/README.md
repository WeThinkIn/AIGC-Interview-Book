# 2170. 使数组变成交替数组的最少操作数

[力扣中国站原题](https://leetcode.cn/problems/minimum-operations-to-make-the-array-alternating/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

每次能修改一个元素，要求隔一位相同、相邻元素不同，求最少修改次数。

## 比较奇偶两侧出现次数最多的两个值

统计偶数位和奇数位各自出现最多的两个值，枚举两侧不同值的组合，求最多能保留多少元素。

## 为什么成立

两侧各自必须统一成一个值。固定另一侧所选值，只会排除当前侧一个候选，最优合法值必然出现在前两名中，或是原本没有出现的新值。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def minimumOperations(self, nums):
        even = Counter(nums[::2]).most_common(2)
        odd = Counter(nums[1::2]).most_common(2)
        even.append((None, 0))
        odd.append((None, 0))
        return len(nums) - max(a + b for x, a in even for y, b in odd if x != y)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

候选不足时添加频数为零的空位。长度为一时，空的一侧无需修改。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
