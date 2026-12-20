# 2369. 检查数组是否存在有效划分

[力扣中国站原题](https://leetcode.cn/problems/check-if-there-is-a-valid-partition-for-the-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

判断数组能否完整划分成相等的两项、相等的三项或连续递增的三项。

## 根据最后两项或三项滚动判断前缀

维护长度分别比当前目标少三、二、一的前缀是否可划分。按末两项和末三项检查允许的块，如果对应前缀也可划分，就得到新的有效前缀。

## 为什么成立

每个有效划分都以一个允许的块结束，去掉该块后的前缀必须同样有效。反过来把合法末块接到有效前缀后面一定合法，因此只需最近三个状态。

## Python 3 实现

```python
class Solution:
    def validPartition(self, nums):
        a, b, c = True, False, nums[0] == nums[1]
        for i in range(2, len(nums)):
            x, y, z = nums[i - 2], nums[i - 1], nums[i]
            valid = (b and y == z) or (a and (x == y == z or x + 2 == y + 1 == z))
            a, b, c = b, c, valid
        return c
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

空前缀可行，单个元素不可行。递增的三项差值必须恰好为一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
