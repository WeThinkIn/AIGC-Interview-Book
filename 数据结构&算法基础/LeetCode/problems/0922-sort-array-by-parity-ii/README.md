# 922. 按奇偶排序数组 II

[力扣中国站原题](https://leetcode.cn/problems/sort-array-by-parity-ii/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

原地重排数组，使每个元素与其下标奇偶性相同。

## 同步查找落错位置的两种元素

检查每个偶数下标，如果这里放了奇数，就沿奇数下标找出下一个偶数，与之交换。

## 为什么成立

落在偶数位的奇数与落在奇数位的偶数个数必然相等。每次交换同时修正两处，两个指针都只向后移动。

## Python 3 实现

```python
class Solution:
    def sortArrayByParityII(self, nums):
        j = 1
        for i in range(0, len(nums), 2):
            if nums[i] % 2:
                while nums[j] % 2:
                    j += 2
                nums[i], nums[j] = nums[j], nums[i]
                j += 2
        return nums
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

数组长度为偶数，奇数和偶数数量相同，匹配指针不会越界。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
