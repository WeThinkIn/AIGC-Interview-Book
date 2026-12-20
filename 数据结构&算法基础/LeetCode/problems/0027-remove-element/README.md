# 27. 移除元素

[力扣中国站原题](https://leetcode.cn/problems/remove-element/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/remove-element/submissions/764033590/)已核对 116/116 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 43.33%。 [查看同语言对比](../../官方判题.md)

原地移除指定值，题目允许改变其余元素的顺序。

## 用未处理区末项填补空位

维护尚未确定的区间 [i, size)。发现指定值就从区间尾部拿一项覆盖它并缩短区间，否则把 i 向右移动一格。

## 为什么成立

每一步都让未处理区少一个位置。保留的前缀始终不含指定值，每次缩短右端都恰好净删除一个指定值。

## Python 3 实现

```python
class Solution:
    def removeElement(self, nums: list[int], val: int) -> int:
        size = len(nums)
        i = 0
        while i < size:
            if nums[i] == val:
                size -= 1
                nums[i] = nums[size]
            else:
                i += 1
        return size
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

覆盖过来的值也可能等于 val，覆盖后不能立即增加 i。需要保持原顺序时应使用稳定写指针。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
