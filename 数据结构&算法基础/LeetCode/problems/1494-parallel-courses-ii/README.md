# 1494. 并行课程 II

[力扣中国站原题](https://leetcode.cn/problems/parallel-courses-ii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

每学期最多上 k 门已满足前置条件的课程，求完成全部课程所需的最少学期。

## 在已完成课程集合上记忆化搜索

把已学课程编码为位集，列出先修要求已经全部满足的课程。若不超过容量就全选，否则只枚举大小为 k 的组合。

## 为什么成立

若一个学期还有空位，将以后才上的一门当前可学课程提前不会破坏任何先修关系，因此某个最优日程总能尽量填满当前学期。剩余课程数除以 k 向上取整是不可突破的下界。

## Python 3 实现

```python
from functools import lru_cache
from itertools import combinations


class Solution:
    def minNumberOfSemesters(self, n, relations, k):
        needs = [0] * n
        for a, b in relations:
            needs[b - 1] |= 1 << (a - 1)
        full = (1 << n) - 1

        @lru_cache(None)
        def solve(done):
            if done == full:
                return 0
            available = [
                1 << i
                for i, p in enumerate(needs)
                if not done >> i & 1 and p & done == p
            ]
            if len(available) <= k:
                return 1 + solve(done | sum(available))
            remain = n - done.bit_count()
            bound = (remain + k - 1) // k
            best = remain
            for chosen in combinations(available, k):
                best = min(best, 1 + solve(done | sum(chosen)))
                if best == bound:
                    break
            return best

        return solve(0)
```

时间为 O(n·3ⁿ) 最坏，辅助空间为 O(2ⁿ+n²)。

## 边界与验证

先修课最迟需要在上一学期完成，同一学期内不能再加入本学期才解锁的课程。题设无环，未完成时总有可学课程。

本地通过 2 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 图 · 动态规划 · 位掩码

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
