# 278. 第一个错误的版本

[力扣中国站原题](https://leetcode.cn/problems/first-bad-version/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/first-bad-version/submissions/764040268/)已核对 24/24 个用例。运行时间 46 ms，击败 **77.95%**，内存 18.9 MB，击败 97.61%。 [查看同语言对比](../../官方判题.md)

版本从某一处开始全部有误，只能通过给定接口检查一个版本是否有误，求最早的错误版本。

## 二分第一个返回真的版本

将候选区间初始化为第一版到第 n 版。检查中点，若有误则保留中点及其左侧，若无误则从下一版继续。

## 为什么成立

错误版本构成连续后缀，中点的判定足以排除半个区间。剩余区间始终包含第一个错误版本，最后只剩它。

## Python 3 实现

```python
class Solution:
    def firstBadVersion(self, n):
        lo, hi = 1, n
        while lo < hi:
            mid = (lo + hi) // 2
            if isBadVersion(mid):
                hi = mid
            else:
                lo = mid + 1
        return lo
```

时间为 O(log n) 次接口调用，辅助空间为 O(1)。

## 边界与验证

题面示例中的错误版本仅用于初始化平台回调。解法只接收版本总数，且必须调用给定的 isBadVersion。

本地通过 2 组公开输入和 82 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

二分查找 · 交互

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
