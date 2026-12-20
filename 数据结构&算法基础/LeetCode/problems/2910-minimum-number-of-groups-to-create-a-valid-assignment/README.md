# 2910. 合法分组的最少组数

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-groups-to-create-a-valid-assignment/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2901-3000.md)

每个盒子只能放同一种编号的球，所有盒子的数量差至多为一，求满足要求的最少盒子数。

## 从大到小尝试最小盒容量

固定最小容量 b，某种球有 c 个，至少要用 ⌈c/(b+1)⌉ 个盒子。若连这些盒子都无法各放 b 个球，该容量无解，否则剩余球每盒补一个即可。

## 为什么成立

可行时每种编号的最少盒数随容量增加而不增，故从大向小遇到的第一个可行方案最优。尝试次数至多为最小频数，它乘以编号种数 u 不会超过 n。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def minGroupsForValidAssignment(self, balls):
        freq = list(Counter(balls).values())
        for size in range(min(freq), 0, -1):
            groups = 0
            for count in freq:
                need = (count + size) // (size + 1)
                if need * size > count:
                    break
                groups += need
            else:
                return groups
```

时间为 期望 O(n)，辅助空间为 O(u)。

## 边界与验证

不能只按最大容量向上取整，还要检查最小容量是否满足。每个编号可以使用多个盒子。

本地通过 1 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
