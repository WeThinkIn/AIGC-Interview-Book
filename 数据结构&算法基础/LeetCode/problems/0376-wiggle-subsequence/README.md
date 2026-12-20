# 376. 摆动序列

[力扣中国站原题](https://leetcode.cn/problems/wiggle-subsequence/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/wiggle-subsequence/submissions/764046398/)已核对 32/32 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 83.28%。 [查看同语言对比](../../官方判题.md)

求相邻差值严格正负交替的最长子序列长度。

## 记录以上升或下降结束的最长摆动序列

维护以最后一步上涨或下跌结束的两个长度。当前值比前一个大时可以延长下降序列，反之延长上升序列，相等时保持两者。

## 为什么成立

同向连续移动时，只保留更高的峰或更低的谷不会影响下一次反向延长。出现方向变化时，上一个极值正好可作为转折点多贡献一项。

## Python 3 实现

```python
class Solution:
    def wiggleMaxLength(self, nums):
        up = down = 1
        for i in range(1, len(nums)):
            if nums[i] > nums[i - 1]:
                up = down + 1
            elif nums[i] < nums[i - 1]:
                down = up + 1
        return max(up, down)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

单个元素是长度一的序列。零差值不能当作一次方向变化。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
