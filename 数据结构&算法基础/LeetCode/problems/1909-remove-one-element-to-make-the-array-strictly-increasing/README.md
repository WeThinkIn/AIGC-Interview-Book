# 1909. 删除一个元素使数组严格递增

[力扣中国站原题](https://leetcode.cn/problems/remove-one-element-to-make-the-array-strictly-increasing/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

判断删去一个元素后能否使数组严格递增。

## 在第一次下降处选择更小的合法末项

首次发现当前数不大于前项时，若可以和前前项直接相接，就保留当前数并删除前项。否则只能跳过当前数。之后再次失序则失败。

## 为什么成立

第一次失序的相邻两项至少要删一个。两种删除都可行时，保留更小的末项对后面的严格递增要求更宽松。若更小值无法接到前缀上，就只剩另一种选择。

## Python 3 实现

```python
class Solution:
    def canBeIncreasing(self, nums):
        prev = nums[0]
        used = False
        for i in range(1, len(nums)):
            x = nums[i]
            if x <= prev:
                if used:
                    return False
                used = True
                if i >= 2 and nums[i - 2] >= x:
                    continue
            prev = x
        return True
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

原本就严格递增时删除末项即可。首对失序时不存在前前项，可直接保留较小值。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
