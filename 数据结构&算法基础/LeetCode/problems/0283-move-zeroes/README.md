# 283. 移动零

[中国站原题](https://leetcode.cn/problems/move-zeroes/) · 双指针 · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [题单](../../README.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/move-zeroes/submissions/764032672/)已核对 75/75 个用例。运行时间 1 ms，击败 **87.39%**，内存 20.2 MB，击败 79.14%。 [查看同语言对比](../../官方判题.md)

原地把所有零移到数组末尾，保留非零数的相对次序。

## 用写指针稳定压缩非零项

读指针从左到右扫描，写指针表示下一个非零数应该落到的位置。读写位置相同时跳过赋值，最后统一把剩下的后缀清零。

## 为什么成立

每轮开始时，已写入前缀恰为已读部分中的全部非零元素，顺序一致。写指针从不超过读指针，覆盖动作不会破坏未来输入。

## Python 3

```python
class Solution:
    def moveZeroes(self, nums: list[int]) -> None:
        write = 0
        for read, value in enumerate(nums):
            if value:
                if write != read:
                    nums[write] = value
                write += 1
        for i in range(write, len(nums)):
            nums[i] = 0
```

时间为 O(n)，辅助空间为 O(1)。

## 对照实现 · 从第一个零开始填补空位

先用列表的内建搜索定位第一个零。之后遇到非零数就放入最早的空位，并把当前下标清零。

每轮开始时，写指针之前的非零序列已有正确顺序，写指针到读指针之间全是零。填入下一个非零值后该性质继续成立。

时间为 O(n)，辅助空间为 O(1)。数组不含零时无需写入。该方法在前段没有零时能跳过很多解释器层面的判断。

```python
class Solution:
    def moveZeroes(self, nums):
        try:
            gap = nums.index(0)
        except ValueError:
            return
        for i in range(gap + 1, len(nums)):
            if nums[i]:
                nums[gap], nums[i] = nums[i], 0
                gap += 1
```

## 边界与验证

与数组尾部互换可能使非零项倒序。检查 [0,1,0,2] 处理后仍应先出现 1。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 最长连续序列](../0128-longest-consecutive-sequence/README.md) · [下一题 · 盛最多水的容器](../0011-container-with-most-water/README.md)
