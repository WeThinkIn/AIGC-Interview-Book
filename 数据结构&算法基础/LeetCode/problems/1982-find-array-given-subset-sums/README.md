# 1982. 从子集的和还原数组

[力扣中国站原题](https://leetcode.cn/problems/find-array-given-subset-sums/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

给出某个长度为 n 的整数数组的所有子集和，恢复任意一个能够产生这些和的数组。

## 按最小差值给子集和配对，用空集确定符号

对子集和排序。最小与次小的差是最小绝对值。按从小到大把剩余最小和 x 与 x 加该差配成一对，分成低组和高组。保留含有零的一组继续还原。

## 为什么成立

从选中所有负数的最小子集出发，改变某个元素的选取状态会增加其绝对值。最小增量对应一个可剥离元素。若低组含零，可将它解释为不含正元素的子集和，否则高组是不含负元素的子集和。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def recoverArray(self, n, sums):
        values = sorted(sums)
        answer = []
        for _ in range(n):
            gap = values[1] - values[0]
            count = Counter(values)
            low = []
            high = []
            for x in values:
                if count[x]:
                    count[x] -= 1
                    count[x + gap] -= 1
                    low.append(x)
                    high.append(x + gap)
            if 0 in low:
                answer.append(gap)
                values = low
            else:
                answer.append(-gap)
                values = high
        return answer
```

时间为 O(n·2ⁿ) 含排序，辅助空间为 O(2ⁿ)。

## 边界与验证

必须按次数配对。若差为零，两个配对值相同，需要消耗两次。当两组都含零时，任取一种可行符号即可。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 计数 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
