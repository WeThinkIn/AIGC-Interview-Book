# 629. K 个逆序对数组

[力扣中国站原题](https://leetcode.cn/problems/k-inverse-pairs-array/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/k-inverse-pairs-array/submissions/764150029/)已核对 81/81 个用例。运行时间 236 ms，击败 **82.54%**，内存 19.3 MB，击败 55.56%。 [查看同语言对比](../../官方判题.md)

统计由 1 到 n 组成且恰有 k 个逆序对的排列数。

## 滑动和统计插入最大元素后的逆序对

把新的最大值插入已有排列，新增逆序对数可从零到新长度减一。用前缀和批量求上一层一个连续区间的总数，再按模数归约。

## 为什么成立

删去最大值可以唯一恢复旧排列和插入位置。不同插入位置分别对应它右边元素的个数，方案互不重叠。反转排列会令每一对位置的逆序关系互换，因此可以对称地取更小的目标。

## Python 3 实现

```python
from itertools import accumulate


class Solution:
    def kInversePairs(self, n, k):
        mod = 1000000007
        limit = n * (n - 1) // 2
        if k > limit:
            return 0
        k = min(k, limit - k)
        dp = [1] + [0] * k
        for size in range(2, n + 1):
            prefix = list(accumulate(dp))
            dp = [x % mod for x in prefix[:size]]
            dp.extend((prefix[j] - prefix[j - size]) % mod for j in range(size, k + 1))
        return dp[k]
```

时间为 O(n(k+1))，辅助空间为 O(k+1)。

## 边界与验证

超过总数上界直接返回零。区间左界越过零时只取有效的前缀和。

本地通过 2 组公开输入和 20 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
