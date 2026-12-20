# 2007. 从双倍数组中还原原数组

[力扣中国站原题](https://leetcode.cn/problems/find-original-array-from-doubled-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

将非负数组与各项的双倍值打乱后给出，恢复任意可行原数组。

## 按从小到大的顺序扣除双倍元素

零单独两两配对。对正数从小到大检查剩余频次，尚未被用作双倍值的每个 x 都必须在原数组中出现，并消耗一个对应的 2x。

## 为什么成立

当前最小未配正数不可能再由更小原数生成，因此其全部剩余副本都只能是原数。按此规则扣除双倍值不会错过可行方案，若库存不足则不可能还原。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def findOriginalArray(self, changed):
        if len(changed) % 2:
            return []
        freq = Counter(changed)
        if freq[0] % 2:
            return []
        ans = [0] * (freq[0] // 2)
        for x in sorted(freq):
            if x and freq[x]:
                c = freq[x]
                if freq[2 * x] < c:
                    return []
                freq[2 * x] -= c
                ans.extend([x] * c)
        return ans
```

时间为 O(n+u log u) 期望，u 为不同数值数，辅助空间为 O(u)，不计结果。

## 边界与验证

奇数长度直接无解。零的双倍仍然是零，零的个数必须为偶数。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
