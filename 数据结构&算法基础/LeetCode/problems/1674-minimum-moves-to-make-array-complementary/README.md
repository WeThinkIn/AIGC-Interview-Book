# 1674. 使数组互补的最少操作次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-moves-to-make-array-complementary/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

修改尽量少的数组项，使每一对首尾对称位置的数值和相同。

## 按目标和的区间变化累计替换代价

把每对的初始代价看作两次替换。原值 a≤b 时，目标和落在 a+1 到 b+L 可少改一次，恰为 a+b 再少改一次。用差分表叠加代价变化。

## 为什么成立

保留 a 或 b 中的一项所能得到的和区间相接或重叠，它们的并集正好是一次修改可达的范围。各对位置独立，给定总和时最少代价可以直接累加。

## Python 3 实现

```python
class Solution:
    def minMoves(self, nums, limit):
        diff = [0] * (2 * limit + 2)
        for i in range(len(nums) // 2):
            a, b = nums[i], nums[-1 - i]
            if a > b:
                a, b = b, a
            diff[a + 1] -= 1
            diff[b + limit + 1] += 1
            diff[a + b] -= 1
            diff[a + b + 1] += 1
        cost = best = len(nums)
        for s in range(2, 2 * limit + 1):
            cost += diff[s]
            if cost < best:
                best = cost
        return best
```

时间为 O(n+L)，L 为数值上限，辅助空间为 O(L)。

## 边界与验证

目标和从二到两倍上限，两端都要检查。差分表还需要为区间结束后的撤销标记留一格。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
