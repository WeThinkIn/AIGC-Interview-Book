# 26. 删除有序数组中的重复项

[力扣中国站原题](https://leetcode.cn/problems/remove-duplicates-from-sorted-array/) · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0001-0100.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/remove-duplicates-from-sorted-array/submissions/764158437/)已核对 362/362 个用例。运行时间 1 ms，击败 **63.64%**，内存 20.4 MB，击败 27.70%。 [查看同语言对比](../../官方判题.md)

原地压缩有序数组，让每个数只保留一次，返回有效前缀长度。

## 与已写入的最后一个值比较

写指针指向下一个可写位置。读取新值时，若前缀为空或新值与已写入的最后一个值不同，就把它追加到前缀。

## 为什么成立

数组已经有序，相同值必然连续。每次只在进入新的一段时写入一次，写指针不会超过尚未读取的位置。

## Python 3 实现

```python
class Solution:
    def removeDuplicates(self, nums: list[int]) -> int:
        write = 0
        for x in nums:
            if not write or x != nums[write - 1]:
                nums[write] = x
                write += 1
        return write
```

时间为 O(n)，辅助空间为 O(1)。

## 对照实现 · 缓存上一种值，避免反复读已写前缀

把最近写下的值保存在局部变量中。遇到新的数才向前缀末尾写入，并同步更新这个变量。

有序数组中同一值只构成一段，只有段首才会触发写入。写指针不会越过当前读取位置，因此尚未访问的数据保持完好。

时间为 O(n)，辅助空间为 O(1)。空数组返回零。整段值都相同时只保留初始元素。

```python
class Solution:
    def removeDuplicates(self, nums):
        if not nums:
            return 0
        last = nums[0]
        end = 1
        for x in nums:
            if x != last:
                last = x
                nums[end] = x
                end += 1
        return end
```

## 边界与验证

题目只检查前 k 项和返回的 k，无需删除后面未使用的元素。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
