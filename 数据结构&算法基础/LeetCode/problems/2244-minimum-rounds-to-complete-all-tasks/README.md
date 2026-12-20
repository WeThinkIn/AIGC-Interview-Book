# 2244. 完成所有任务需要的最少轮数

[力扣中国站原题](https://leetcode.cn/problems/minimum-rounds-to-complete-all-tasks/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

每轮必须完成同一难度的两项或三项任务，求完成全部任务的最少轮数。

## 分难度统计并按三项一轮向上取整

按难度统计任务数量。出现单独一项时立即判为无解，其他数量分别除以三向上取整并求和。

## 为什么成立

每轮至多完成三项，向上取整给出下界。余二可单独安排一轮，余一且任务数至少四时，把一组三项和这一项改成两组两项，仍能达到下界。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def minimumRounds(self, tasks):
        rounds = 0
        for c in Counter(tasks).values():
            if c == 1:
                return -1
            rounds += (c + 2) // 3
        return rounds
```

时间为 O(n)，辅助空间为 O(d)，d 为不同难度数。

## 边界与验证

每种难度都要独立安排，不能用另一种难度补足仅有一项的组。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
