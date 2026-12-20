# 80. 删除有序数组中的重复项 II

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/80/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 以连续段为单位写回前两个元素

同一个数在有序数组中只会形成一个连续段。每段最多复制两个数，写指针从不超过已读位置，覆盖不会污染尚未检查的值。时间 O(n)，辅助空间 O(1)。

该 Python 3 版本已通过 2 组公开样例和 100 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def removeDuplicates(self, nums: list[int]) -> int:
        write = i = 0
        while i < len(nums):
            x = nums[i]
            start = i
            while i < len(nums) and nums[i] == x:
                i += 1
            nums[write] = x
            write += 1
            if i - start > 1:
                nums[write] = x
                write += 1
        return write
```
