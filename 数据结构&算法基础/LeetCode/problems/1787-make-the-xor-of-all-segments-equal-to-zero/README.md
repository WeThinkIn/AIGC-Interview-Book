# 1787. 使所有区间的异或结果为零

[力扣中国站原题](https://leetcode.cn/problems/make-the-xor-of-all-segments-equal-to-zero/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

修改尽量少的元素，使每个长度为 k 的连续区间异或都等于零。

## 按下标模 k 分组并最大化可保留元素数

相邻窗口相消得到相隔 k 的元素必须相等。按下标余数分组，令状态保存已选各组代表值异或为 j 时能保留的最多元素数。当前组全改可达到任意异或，再按已有值频次争取保留更多。

## 为什么成立

分组相等后所有窗口都含每组恰好一个值，只需各组代表值异或为零。给定旧状态和新状态，组值由二者异或唯一确定。若值在组中就获得其频数，否则保留零个。输入以上的高位可统一清零，不会增加修改数。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def minChanges(self, nums, k):
        groups = [Counter(nums[i::k]) for i in range(k)]
        size = 1 << max(nums).bit_length()
        dp = [-len(nums)] * size
        dp[0] = 0
        for group in groups:
            nxt = [max(dp)] * size
            for x, c in group.items():
                for j, v in enumerate(dp):
                    if v + c > nxt[j ^ x]:
                        nxt[j ^ x] = v + c
            dp = nxt
        return len(nums) - dp[0]
```

时间为 O(nU)，U 为覆盖所有输入值的二次幂，至多 1024，辅助空间为 O(n+U)。

## 边界与验证

k 为一时只能把所有非零数改为零。全零输入只需要一个异或状态。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 哈希表 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
