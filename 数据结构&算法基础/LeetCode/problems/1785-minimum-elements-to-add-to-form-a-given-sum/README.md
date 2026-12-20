# 1785. 构成特定和需要添加的最少元素

[力扣中国站原题](https://leetcode.cn/problems/minimum-elements-to-add-to-form-a-given-sum/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

可追加绝对值不超过指定上限的整数，求使总和达到目标的最少新增项数。

## 以剩余差额除以每项绝对值上限

求出数组和与目标的绝对差，除以每项能补的最大值并向上取整。

## 为什么成立

每个新增值最多补一个上限，所以至少需要向上取整后的项数。先取若干个与差额同号的满额值，再按需补上余数即可达到下界。

## Python 3 实现

```python
class Solution:
    def minElements(self, nums, limit, goal):
        return (abs(goal - sum(nums)) + limit - 1) // limit
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

已有总和等于目标时返回零。差为负数时选择负数补足。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
