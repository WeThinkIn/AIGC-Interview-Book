# 912. 排序数组

[力扣中国站原题](https://leetcode.cn/problems/sort-an-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

不用内置排序或堆操作，把整数数组按非递减顺序排列。

## 手写原地堆排序

从最后一个非叶节点起逐个向下调整，建成大顶堆。交换堆顶和末尾后缩小堆，把新的堆顶沿较大的孩子方向下沉。

## 为什么成立

建堆时孩子所在子树已经满足堆序。每次取出的根都是未排序区间的最大值，放到该区间最后后，右侧有序部分扩大一位。

## Python 3 实现

```python
class Solution:
    def sortArray(self, nums):
        def sink(i, end):
            v = nums[i]
            j = 2 * i + 1
            while j < end:
                if j + 1 < end and nums[j] < nums[j + 1]:
                    j += 1
                if v >= nums[j]:
                    break
                nums[i] = nums[j]
                i = j
                j = i * 2 + 1
            nums[i] = v

        n = len(nums)
        for i in range(n // 2 - 1, -1, -1):
            sink(i, n)
        for end in range(n - 1, 0, -1):
            nums[0], nums[end] = nums[end], nums[0]
            sink(0, end)
        return nums
```

时间为 O(n log n)，辅助空间为 O(1)。

## 边界与验证

下沉使用循环，只有左孩子时不读右孩子。负数与重复值按普通大小比较处理。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 分治 · 桶排序 · 计数排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
