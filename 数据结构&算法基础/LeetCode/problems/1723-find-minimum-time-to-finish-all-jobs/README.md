# 1723. 完成所有工作的最短时间

[力扣中国站原题](https://leetcode.cn/problems/find-minimum-time-to-finish-all-jobs/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

把所有工作分给 k 名工人，使最大个人总工时最小。

## 按工时降序分配并跳过等负载分支

先让每份工作交给当前最空闲的人得到上界。再从最长工作开始回溯，跳过相同负载，以及已不能改进上界的分配。

## 为什么成立

负载相同的工人互换身份不影响后续结果。加入更多正工时只会增大负载。最长单项和平均数向上取整都是下界，达到较大者时就不可能再改善。

## Python 3 实现

```python
class Solution:
    def minimumTimeRequired(self, jobs, k):
        jobs = sorted(jobs, reverse=True)
        load = [0] * k
        total = sum(jobs)
        floor = max(jobs[0], (total + k - 1) // k)
        for job in jobs:
            load[load.index(min(load))] += job
        best = max(load)
        load = [0] * k

        def assign(i, peak):
            nonlocal best
            if peak >= best or best == floor:
                return
            if i == len(jobs):
                best = peak
                return
            x = jobs[i]
            seen = set()
            for j, v in enumerate(load):
                if v in seen or v + x >= best:
                    continue
                seen.add(v)
                load[j] += x
                assign(i + 1, max(peak, v + x))
                load[j] = v
                if not v or best == floor:
                    break

        assign(0, 0)
        return best
```

时间为 O(n log n+kⁿ⁺¹) 保守上界，辅助空间为 O(nk)。

## 边界与验证

空闲工人只需尝试一个。只有一名工人时上下界都是总工时。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 动态规划 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
