# 2551. 将珠子放入背包中

[力扣中国站原题](https://leetcode.cn/problems/put-marbles-in-bags/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

把连续的珠子分成 k 袋，每袋按首尾权值之和计分，求最高分与最低分之差。

## 把每道分隔线换成两侧珠子的权值和

首尾珠子固定计入。每个分隔位置额外贡献相邻两颗珠子的权值之和，排序后分别选最大的和最小的 k 减一项。

## 为什么成立

任取不同的 k 减一处分隔都得到合法分组，各分隔的贡献相互独立。因此两端取值分别实现最大与最小总分，固定部分相消。

## Python 3 实现

```python
from itertools import pairwise


class Solution:
    def putMarbles(self, weights, k):
        if k == 1 or k == len(weights):
            return 0
        cuts = sorted(x + y for x, y in pairwise(weights))
        return sum(cuts[1 - k :]) - sum(cuts[: k - 1])
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

只分一袋或每颗珠子单独一袋时只有一个方案，直接返回零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
