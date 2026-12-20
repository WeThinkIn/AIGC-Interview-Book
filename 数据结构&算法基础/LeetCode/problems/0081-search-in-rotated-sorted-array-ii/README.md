# 81. 搜索旋转排序数组 II

[力扣中国站原题](https://leetcode.cn/problems/search-in-rotated-sorted-array-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/search-in-rotated-sorted-array-ii/submissions/764035527/)已核对 286/286 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.5 MB，击败 32.56%。 [查看同语言对比](../../官方判题.md)

判断含重复元素的旋转有序数组中是否出现目标值。

## 端点相同时先消除二分歧义

先查中点。若左端、中点、右端三者相同，就缩去两个端点。其余情况下判断哪一半有序，再根据目标是否落在有序值域中缩小范围。

## 为什么成立

三点相同时，中点已经确认不等于目标，两端同样可以排除。消除这一歧义后，至少一侧能由端点顺序确定是否有序，可以安全删除不可能包含答案的一半。

## Python 3 实现

```python
class Solution:
    def search(self, nums: list[int], target: int) -> bool:
        lo, hi = 0, len(nums) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            x = nums[mid]
            if x == target:
                return True
            if nums[lo] == x == nums[hi]:
                lo += 1
                hi -= 1
            elif nums[lo] <= x:
                if nums[lo] <= target < x:
                    hi = mid - 1
                else:
                    lo = mid + 1
            elif x < target <= nums[hi]:
                lo = mid + 1
            else:
                hi = mid - 1
        return False
```

时间为 最坏 O(n)，每轮能排除半区时 O(log n)，辅助空间为 O(1)。

## 边界与验证

大量相同元素会使每轮只能推进常数个位置。例如数组中只有一个不同的值时，无法保证对数时间。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
