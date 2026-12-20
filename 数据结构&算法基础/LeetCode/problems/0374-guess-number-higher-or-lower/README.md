# 374. 猜数字大小

[力扣中国站原题](https://leetcode.cn/problems/guess-number-higher-or-lower/) · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0301-0400.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/guess-number-higher-or-lower/submissions/764146534/)已核对 25/25 个用例。运行时间 50 ms，击败 **51.49%**，内存 19 MB，击败 62.16%。 [查看同语言对比](../../官方判题.md)

在一到 n 中猜一个固定数字，接口会告知猜测偏大、偏小或恰好相等。

## 用反馈方向缩小闭区间

每轮询问候选区间的中点。若反馈为负则猜大了，删除中点及其右侧。反馈为正则删除中点及其左侧。命中可直接返回。

## 为什么成立

每种反馈都能证明被删部分不含目标。剩余区间始终包含唯一的答案，长度每轮至少减半。

## Python 3 实现

```python
class Solution:
    def guessNumber(self, n):
        lo, hi = 1, n
        while lo < hi:
            mid = (lo + hi) // 2
            result = guess(mid)
            if result < 0:
                hi = mid - 1
            elif result > 0:
                lo = mid + 1
            else:
                return mid
        return lo
```

时间为 O(log n) 次接口调用，辅助空间为 O(1)。

## 对照实现 · 对单调判断做标准库二分

把每个候选 x 映射到 guess(x) 是否小于等于零，在惰性整数区间上寻找第一个真值。

候选小于目标时反馈为正，从目标位置开始反馈为零或负，单调布尔序列的左边界就是目标。

时间为 O(log n)，辅助空间为 O(1)。从下标一开始，避免非法查询零。需要 Python 3.10 或更新版本支持 bisect 的 key 参数。

```python
from bisect import bisect_left


class Solution:
    def guessNumber(self, n):
        return bisect_left(range(n + 1), True, lo=1, key=lambda x: guess(x) <= 0)
```

## 边界与验证

平台返回 −1 代表当前猜测比目标大，更新方向容易写反。只有一个候选时可以直接返回。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

二分查找 · 交互

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
