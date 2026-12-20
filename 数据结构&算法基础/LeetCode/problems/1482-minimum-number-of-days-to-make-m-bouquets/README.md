# 1482. 制作 m 束花所需的最少天数

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-days-to-make-m-bouquets/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

每束需要连续 k 朵已经开放且未被使用的花，求能做出 m 束的最早日期。

## 二分最早可用日期并贪心分束

对日期二分，把已开放的连续段从左到右每满 k 朵就做一束，检验能否达到目标。

## 为什么成立

长度 L 的连续开放段至多做出 L 除以 k 向下取整束，顺序分组恰能达到上界。日期增大只会让更多花开放，可行性单调。

## Python 3 实现

```python
class Solution:
    def minDays(self, bloomDay, m, k):
        if m * k > len(bloomDay):
            return -1
        lo, hi = min(bloomDay), max(bloomDay)
        while lo < hi:
            mid = (lo + hi) // 2
            made = run = 0
            for x in bloomDay:
                if x > mid:
                    run = 0
                else:
                    run += 1
                    if run == k:
                        run = 0
                        made += 1
                        if made == m:
                            break
            if made >= m:
                hi = mid
            else:
                lo = mid + 1
        return lo
```

时间为 O(n log(D+2))，D 为开花日跨度，辅助空间为 O(1)。

## 边界与验证

总花数不足时直接返回负一。遇到未开放花朵必须清空连续计数。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
