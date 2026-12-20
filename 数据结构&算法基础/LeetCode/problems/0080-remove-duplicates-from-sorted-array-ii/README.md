# 80. 删除有序数组中的重复项 II

[力扣中国站原题](https://leetcode.cn/problems/remove-duplicates-from-sorted-array-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/remove-duplicates-from-sorted-array-ii/submissions/764035478/)已核对 170/170 个用例。运行时间 1 ms，击败 **79.05%**，内存 20.9 MB，击败 44.38%。 [查看同语言对比](../../官方判题.md)

原地压缩升序数组，每种数字最多留下两项。

## 检查已写前缀的倒数第二项

前两项可以直接写入。以后把读到的 x 与写指针前两个位置的值比较，不相等才写入。

## 为什么成立

已写前缀是非降序的。若倒数第二项已经等于 x，最后一项也必然等于 x，继续写入就会超量。若不同，前缀中至多有一个 x。

## Python 3 实现

```python
class Solution:
    def removeDuplicates(self, nums: list[int]) -> int:
        write = 0
        for x in nums:
            if write < 2 or nums[write - 2] != x:
                nums[write] = x
                write += 1
        return write
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

比较对象是压缩后的有效前缀。若比较原读取位置之前的数，原地改写可能已经改变它。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
