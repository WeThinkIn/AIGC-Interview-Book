# 2530. 执行 K 次操作后的最大分数

[力扣中国站原题](https://leetcode.cn/problems/maximal-score-after-applying-k-operations/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

每步选一个数加入得分，再把它替换成除以三向上取整的数，求 k 步后最高得分。

## 按可获得的当前最大分数反复取堆顶

对原数取负构建小根堆，每轮选择当前最大值计入得分，然后在堆顶用负数整除三完成向上取整的替换。

## 为什么成立

每个原数后续可贡献的得分形成一条非递增序列，任意后续项都不会高于当前可取的首项。每次选所有首项中的最大者，相当于按顺序取所有序列中最大的 k 项。

## Python 3 实现

```python
from heapq import heapify, heapreplace


class Solution:
    def maxKelements(self, nums, k):
        q = [-v for v in nums]
        heapify(q)
        ans = 0
        for i in range(k):
            if q[0] == -1:
                return ans + k - i
            x = q[0]
            ans -= x
            heapreplace(q, x // 3)
        return ans
```

时间为 O(n + k log(n+1))，辅助空间为 O(n)。

## 边界与验证

负数向下整除的相反数就是正数向上取整。所有元素都变成一时，余下每步只能得一分。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
