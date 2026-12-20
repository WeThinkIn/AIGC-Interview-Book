# LCR 170. 交易逆序对的总数

[力扣中国站原题](https://leetcode.cn/problems/shu-zu-zhong-de-ni-xu-dui-lcof/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

统计数组中前一个值严格大于后一个值的下标对总数。

## 把历史交易值压缩为排名，倒序统计更小的值

将不同取值排序并分配连续排名。自右向左扫描，树状数组中保存右侧各排名的出现次数。查询严格小于当前排名的频次之和，再将当前值登记。

## 为什么成立

每对逆序只在扫描到它左端点时统计。此时右端点已登记而且排名更低，恰好被前缀查询覆盖，反之被覆盖的每个元素都构成一个逆序。

## Python 3 实现

```python
from bisect import bisect_left


class Solution:
    def reversePairs(self, record):
        ordered = sorted(set(record))
        m = len(ordered)
        tree = [0] * (m + 1)
        answer = 0
        for x in reversed(record):
            pos = bisect_left(ordered, x) + 1
            j = pos - 1
            while j:
                answer += tree[j]
                j -= j & -j
            j = pos
            while j <= m:
                tree[j] += 1
                j += j & -j
        return answer
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

相同数值不是逆序，需要查询当前排名减一为止的前缀。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树状数组 · 线段树 · 数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
