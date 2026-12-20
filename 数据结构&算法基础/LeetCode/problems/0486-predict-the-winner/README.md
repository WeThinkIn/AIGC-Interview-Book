# 486. 预测赢家

[力扣中国站原题](https://leetcode.cn/problems/predict-the-winner/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/predict-the-winner/submissions/764051995/)已核对 67/67 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 89.97%。 [查看同语言对比](../../官方判题.md)

双方轮流从数组两端取数并累加，判断在最优策略下先手能否至少打平。

## 滚动维护当前玩家能取得的净胜分

定义区间状态为轮到的人相对另一方能得到的最大分差。选择一个端点后换对方行动，所得分差为该端点值减去剩余区间的状态。

## 为什么成立

每步合法行动只有左右两种，且对手也会让自己的分差最大。因此两种净收益的最大值准确表示最优策略。单元素区间的分差是该元素自身。

## Python 3 实现

```python
class Solution:
    def predictTheWinner(self, nums):
        dp = nums[:]
        for left in range(len(nums) - 2, -1, -1):
            dp[left] = nums[left]
            for right in range(left + 1, len(nums)):
                dp[right] = max(nums[left] - dp[right], nums[right] - dp[right - 1])
        return dp[-1] >= 0
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

左端点倒序、右端点正序更新一维表。最终分差为零时按题意先手也获胜。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

递归 · 极小化极大 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
