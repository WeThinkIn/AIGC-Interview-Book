# 1799. N 次操作后的最大分数和

[力扣中国站原题](https://leetcode.cn/problems/maximize-score-after-n-operations/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

每轮删去两个数得到轮次乘以最大公约数的分数，求删完所有数的最高总分。

## 枚举最后配对的两个下标并缓存子集最优分数

预先计算所有下标对的掩码和最大公约数。对偶数个元素的集合枚举最后一轮所用的配对，最后轮次等于集合大小的一半。

## 为什么成立

任意操作序列都有一个最后配对，此前操作恰好用完剩余集合。最后一轮收益只取决于本对和轮次，因此用剩余集合的最优值替换前面的得分一定可行。

## Python 3 实现

```python
from math import gcd
from functools import lru_cache


class Solution:
    def maxScore(self, nums):
        n = len(nums)
        pairs = [
            ((1 << i) | (1 << j), gcd(nums[i], nums[j]))
            for i in range(n)
            for j in range(i)
        ]

        @lru_cache(None)
        def best(mask):
            if not mask:
                return 0
            step = mask.bit_count() // 2
            return max(step * g + best(mask ^ p) for p, g in pairs if mask & p == p)

        return best((1 << n) - 1)
```

时间为 O(N²·2^N+N² log U)，N 为数组长度，U 为最大值，辅助空间为 O(2^N+N²)。

## 边界与验证

轮次权重不同，不能强制固定某个数在最后一轮出现。数值相同的元素也按下标区分。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
