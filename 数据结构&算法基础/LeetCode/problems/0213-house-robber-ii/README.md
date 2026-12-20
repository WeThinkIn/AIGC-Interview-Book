# 213. 打家劫舍 II

[力扣中国站原题](https://leetcode.cn/problems/house-robber-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/house-robber-ii/submissions/764039816/)已核对 75/75 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 54.42%。 [查看同语言对比](../../官方判题.md)

环形排列的房屋中不能同时取相邻两家的金额，求最多可取得的总额。

## 断开首尾相邻的约束，比较两条线性街道

分别计算不取最后一家和不取第一家的最优值。每个线性区间维护前一位置与前两位置的最优总额，比较本次跳过或选取。

## 为什么成立

任何可行方案至少排除首尾中的一家，因此必属于两种线性问题之一。线性问题里的合法方案也不会违反环形的首尾约束。

## Python 3 实现

```python
class Solution:
    def rob(self, nums):
        if len(nums) == 1:
            return nums[0]

        def best(left, right):
            a = b = 0
            for i in range(left, right):
                a, b = b, max(b, a + nums[i])
            return b

        return max(best(0, len(nums) - 1), best(1, len(nums)))
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

单个房屋需单独返回。按下标范围扫描，避免数组切片产生额外线性空间。

本地通过 3 组公开输入和 90 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
