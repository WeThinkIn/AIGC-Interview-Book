# 905. 按奇偶排序数组

[力扣中国站原题](https://leetcode.cn/problems/sort-array-by-parity/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

把所有偶数移到所有奇数之前，组内次序任意。

## 左右指针原地分隔奇偶数

从两端跳过已放对的元素，遇到左奇右偶就交换，再继续向中间靠拢。

## 为什么成立

左指针之前始终都是偶数，右指针之后始终都是奇数。剩下最多一个元素时，无论其奇偶性都能放在两段之间。

## Python 3 实现

```python
class Solution:
    def sortArrayByParity(self, nums):
        i, j = 0, len(nums) - 1
        while i < j:
            if nums[i] % 2 == 0:
                i += 1
            elif nums[j] % 2:
                j -= 1
            else:
                nums[i], nums[j] = nums[j], nums[i]
                i += 1
                j -= 1
        return nums
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

修改输入数组。零是偶数，不要求稳定排序。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
