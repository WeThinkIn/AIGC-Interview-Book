# 1338. 数组大小减半

[力扣中国站原题](https://leetcode.cn/problems/reduce-array-size-to-the-half/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

选取尽量少的不同整数并删除其所有副本，使数组长度至少减少一半。

## 按出现次数分桶并优先删除高频值

先统计每个整数的出现次数，再记录各种频次对应多少个不同整数。从高频到低频整桶扣减剩余目标。

## 为什么成立

相同数量的选择中，优先选择出现次数最多的值能删掉最多元素。第一次满足目标时的选择数量因此最小。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def minSetSize(self, arr):
        freq = Counter(arr)
        buckets = [0] * (len(arr) + 1)
        for times in freq.values():
            buckets[times] += 1
        need = len(arr) // 2
        ans = 0
        for f in range(len(arr), 0, -1):
            if not buckets[f]:
                continue
            take = min(buckets[f], (need + f - 1) // f)
            need -= take * f
            ans += take
            if need <= 0:
                return ans
        return ans
```

时间为 O(n) 期望，辅助空间为 O(n)。

## 边界与验证

最后一桶未必需要取完，按剩余个数除以频次向上取整即可。题目保证数组长度为偶数。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
