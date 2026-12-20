# 287. 寻找重复数

[中国站原题](https://leetcode.cn/problems/find-the-duplicate-number/) · 技巧 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/find-the-duplicate-number/submissions/764031328/)已核对 59/59 个用例。运行时间 30 ms，击败 **60.35%**，内存 32.9 MB，击败 68.34%。 [查看同语言对比](../../官方判题.md)

长度为 n+1 的数组中，每项位于 1 到 n，只有一个数重复。要求不改数组并使用常数额外空间。

## 把数组看成从下标到数值的函数图

从下标零出发，下一位置由 nums[i] 决定。快慢指针分别走两步和一步，相遇后再从零放出一个指针，让它与相遇点的指针同步前进。

## 为什么成立

零没有入边，从零出发一定先经过一段非环路径再进入环。入口同时有来自路径和来自环的两条入边，因而它对应重复值。相遇时慢指针走过的距离为环长整数倍，换头后会在入口再次相遇。

## Python 3

```python
class Solution:
    def findDuplicate(self, nums):
        slow = fast = 0
        while True:
            slow = nums[slow]
            fast = nums[nums[fast]]
            if slow == fast:
                break
        entry = 0
        while entry != slow:
            entry, slow = nums[entry], nums[slow]
        return entry
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

重复值可以出现两次以上。对数组求和再减去 1 到 n 的总和并不总能得到重复值。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 下一个排列](../0031-next-permutation/README.md)
